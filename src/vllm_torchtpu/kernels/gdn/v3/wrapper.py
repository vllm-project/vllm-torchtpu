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

import dataclasses
import functools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.gdn.v3 import (
    compute_conv1d,
    compute_gdn,
    compute_kda,
    config,
    memory_ref,
    metadata,
    tiling,
    vmem_ldst,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def _run_2d_conv1d_and_load_large(
    qkv_slot_ref: jax.Ref,
    b_slot_ref: jax.Ref,
    a_slot_ref: jax.Ref,
    prev_conv: jax.Array,
    conv_weight: jax.Array,
    conv_bias: jax.Array | None,
    conv_state_out_slot_ref: jax.Ref,
    carry_conv_scratch_ref: jax.Ref | None,
    metadata_ref: memory_ref.MetadataRef,
    p_id: jax.Array,
    real_sizes: jax.Array,
    cfg: config.GDNConfig,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run 2D [C, dim] Conv1D + direct head slice in VMEM without 3D HBM reshape."""
    c_sz = cfg.chunk_size
    prev_k = cfg.prev_kernel_size
    dim = cfg.dim_size
    real_size = real_sizes[0]

    qkv_2d = qkv_slot_ref[...].astype(jnp.float32)
    conv_weight_2d = conv_weight[:, 0, :]
    if prev_k > 0:
        prev_conv_2d = jnp.concatenate([prev_conv[0, k] for k in range(prev_k)], axis=0)
        buf = jnp.concatenate([prev_conv_2d, qkv_2d], axis=0)
    else:
        buf = qkv_2d

    conv_out = buf[0:c_sz] * conv_weight_2d[0:1]
    for k in range(1, cfg.kernel_size):
        conv_out = conv_out + buf[k : k + c_sz] * conv_weight_2d[k : k + 1]
    if conv_bias is not None:
        conv_out = conv_out + conv_bias.reshape(1, -1)

    if prev_k > 0:
        new_conv_2d = jnp.stack(
            [buf[c_sz + j : c_sz + j + 1] for j in range(prev_k)], axis=0
        )[None]
        conv_state_out_slot_ref[...] = new_conv_2d[:, None].astype(
            conv_state_out_slot_ref.dtype
        )
        if carry_conv_scratch_ref is not None:
            carry_conv_scratch_ref[...] = new_conv_2d

        is_last = metadata_ref.p_id_is_last_tile[p_id, 0]
        need_tail = is_last != 0
        if metadata_ref.s_idx_to_prefill_ckpt_row is not None:
            need_tail = jnp.logical_or(
                need_tail, metadata_ref.is_prefill_ckpt_tile(p_id, 0)
            )

        @pl.when(jnp.logical_and(need_tail, real_size < c_sz))
        def _update_tail_conv():
            total_rows = prev_k + c_sz
            pad_rows = (8 - (total_rows % 8)) % 8
            buf_p = jnp.pad(buf, ((0, pad_rows), (0, 0))) if pad_rows > 0 else buf
            iota = jax.lax.broadcasted_iota(jnp.int32, (total_rows + pad_rows, dim), 0)
            rows = [
                jnp.sum(
                    jnp.where(iota == real_size + j, buf_p, 0.0),
                    axis=0,
                    keepdims=True,
                )
                for j in range(prev_k)
            ]
            tail_conv = jnp.stack(rows, axis=0)[None]
            conv_state_out_slot_ref[...] = tail_conv[:, None].astype(
                conv_state_out_slot_ref.dtype
            )
            if carry_conv_scratch_ref is not None:
                carry_conv_scratch_ref[...] = tail_conv

    qkv_silu = jax.nn.silu(conv_out)
    k_offset = cfg.num_kq_heads * cfg.kq_head_dim
    v_offset = 2 * k_offset
    q_large = jnp.stack(
        [
            qkv_silu[:, h * cfg.kq_head_dim : (h + 1) * cfg.kq_head_dim]
            for h in range(cfg.num_kq_heads)
        ],
        axis=0,
    )[None]
    k_large = jnp.stack(
        [
            qkv_silu[
                :,
                k_offset + h * cfg.kq_head_dim : k_offset + (h + 1) * cfg.kq_head_dim,
            ]
            for h in range(cfg.num_kq_heads)
        ],
        axis=0,
    )[None]
    v_large = jnp.stack(
        [
            qkv_silu[
                :,
                v_offset + h * cfg.v_head_dim : v_offset + (h + 1) * cfg.v_head_dim,
            ]
            for h in range(cfg.num_v_heads)
        ],
        axis=0,
    )[None]
    b_large = b_slot_ref[...].astype(jnp.float32)[None, None]
    a_large = a_slot_ref[...].astype(jnp.float32)[None, None]
    return q_large, k_large, v_large, b_large, a_large


def _conv1d_roll_2d_k4(
    qkv_raw: jax.Array,
    prev_conv: jax.Array,
    conv_weight_2d: jax.Array,
    conv_bias: jax.Array | None,
) -> jax.Array:
    """Bit-exact causal Conv1D (kernel_size=4) via in-dtype pltpu.roll + SiLU."""
    n_rows = qkv_raw.shape[0]
    qkv_f = qkv_raw.astype(jnp.float32)
    p1 = pltpu.roll(qkv_raw, 1, axis=0).astype(jnp.float32)
    p2 = pltpu.roll(qkv_raw, 2, axis=0).astype(jnp.float32)
    p3 = pltpu.roll(qkv_raw, 3, axis=0).astype(jnp.float32)
    ir = jax.lax.broadcasted_iota(jnp.int32, (n_rows, 1), 0)
    s1 = jnp.where(ir == 0, prev_conv[2], p1)
    s2 = jnp.where(ir == 0, prev_conv[1], jnp.where(ir == 1, prev_conv[2], p2))
    s3 = jnp.where(
        ir == 0,
        prev_conv[0],
        jnp.where(ir == 1, prev_conv[1], jnp.where(ir == 2, prev_conv[2], p3)),
    )
    conv_out = (
        s3 * conv_weight_2d[0:1]
        + s2 * conv_weight_2d[1:2]
        + s1 * conv_weight_2d[2:3]
        + qkv_f * conv_weight_2d[3:4]
    )
    if conv_bias is not None:
        conv_out = conv_out + conv_bias.reshape(1, -1)
    return jax.nn.silu(conv_out)


def _gdn_schur_sub_chunk_tpu(
    qkv_sub: jax.Array,
    b_sub: jax.Array,
    a_sub: jax.Array,
    real_size_sub: jax.Array,
    state_prev: jax.Array,
    neg_exp_a_log: jax.Array,
    dt_bias_v: jax.Array,
    cfg: config.GDNConfig,
) -> tuple[jax.Array, jax.Array]:
    """Run one bit-exact C-row Schur GDN sub-chunk inside the TPU Pallas kernel."""
    c_sz = cfg.sub_chunk_size
    n_kq = cfg.num_kq_heads
    n_v = cfg.num_v_heads
    d_k = cfg.kq_head_dim
    d_v = cfg.v_head_dim
    v_per_kq = cfg.v_per_kq_head
    kq_dim = n_kq * d_k

    def _dot(x: jax.Array, y: jax.Array, dn) -> jax.Array:
        # Inside TPU Pallas kernels default jax.lax.dot rounds fp32 operands to
        # bf16 on the MXU; explicit cast halves VMEM spill width bit-exactly.
        return jax.lax.dot(
            x.astype(jnp.bfloat16),
            y.astype(jnp.bfloat16),
            dimension_numbers=dn,
            preferred_element_type=jnp.float32,
        )

    dn_kk = (((2,), (2,)), ((0,), (0,)))
    dn_mm = (((2,), (1,)), ((0,), (0,)))
    dn_tn = (((1,), (1,)), ((0,), (0,)))

    q_l = qkv_sub[:, :kq_dim].reshape(c_sz, n_kq, d_k).swapaxes(0, 1)
    k_l = qkv_sub[:, kq_dim : 2 * kq_dim].reshape(c_sz, n_kq, d_k).swapaxes(0, 1)
    v_l = (
        qkv_sub[:, 2 * kq_dim : 2 * kq_dim + n_v * d_v]
        .reshape(c_sz, n_v, d_v)
        .swapaxes(0, 1)
    )
    iota = jax.lax.broadcasted_iota(jnp.int32, (1, c_sz, 1), 1)
    mask = iota < real_size_sub
    q_m = jnp.where(mask, q_l, 0.0)
    k_m = jnp.where(mask, k_l, 0.0)
    if cfg.fast_prefill_math:
        q_l = (
            q_m
            * jax.lax.rsqrt(jnp.sum(q_m * q_m, axis=-1, keepdims=True) + 1e-6)
            * (d_k**-0.5)
        )
        k_l = k_m * jax.lax.rsqrt(jnp.sum(k_m * k_m, axis=-1, keepdims=True) + 1e-6)
    else:
        q_l = compute_gdn.l2_norm(q_m) * (d_k**-0.5)
        k_l = compute_gdn.l2_norm(k_m)
    v_l = jnp.where(mask, v_l, 0.0)

    beta = jnp.where(mask, jax.nn.sigmoid(b_sub[None]), 0.0)
    gating_log = jnp.where(
        mask, neg_exp_a_log * jax.nn.softplus(a_sub[None] + dt_bias_v), 0.0
    )

    if cfg.fast_prefill_math:
        g_cs = gating_log
        step = 1
        while step < c_sz:
            g_cs = g_cs + jnp.pad(g_cs[:, :-step, :], ((0, 0), (step, 0), (0, 0)))
            step *= 2
    else:
        g_list = [gating_log[:, :1]]
        for row in range(1, c_sz):
            g_list.append(g_list[-1] + gating_log[:, row : row + 1])
        g_cs = jnp.concat(g_list, axis=1)

    g_cs_h = compute_gdn.fused_transpose_broadcast(
        g_cs, src_dim=2, dst_dim=0, dst_size=n_v
    )
    beta_h = compute_gdn.fused_transpose_broadcast(
        beta, src_dim=2, dst_dim=0, dst_size=n_v
    )
    g_t = compute_gdn.fused_transpose_broadcast(g_cs_h, src_dim=1, dst_dim=2)
    g_diff = g_cs_h - g_t

    ir = jax.lax.broadcasted_iota(jnp.int32, (1, c_sz, c_sz), 1)
    ic = jax.lax.broadcasted_iota(jnp.int32, (1, c_sz, c_sz), 2)
    ident_m = ir == ic
    sl_m = ir > ic
    low_m = ir >= ic
    g_map = jnp.exp(jnp.where(low_m, g_diff, 0.0))
    g_bwd = jnp.exp(-g_diff[..., -1:])
    g_fwd = jnp.exp(g_cs_h)
    g_last = g_fwd[:, -1:]
    g_map_m = jnp.where(sl_m, g_map, 0.0)

    q_rep = jnp.repeat(q_l, v_per_kq, axis=0)
    k_rep = jnp.repeat(k_l, v_per_kq, axis=0)
    k_beta = k_rep * beta_h
    if cfg.fast_prefill_math:
        kkt_u = _dot(k_l, k_l, dn_kk)
        beta_kkt = beta_h * jnp.repeat(kkt_u, v_per_kq, axis=0)
    else:
        beta_kkt = _dot(k_beta, k_rep, dn_kk)
    t = jnp.where(ident_m, 1.0, g_map_m * beta_kkt)

    eye = jnp.where(ident_m, 1.0, 0.0).astype(jnp.float32)
    lm = jnp.where(sl_m, t, 0.0)
    m1 = (ir == (ic + 1)) & ((ic % 2) == 0)
    inv = eye - jnp.where(m1, lm, 0.0)
    bs = 2
    while bs < c_sz:
        ms = ((ir // bs) == ((ic // bs) + 1)) & (((ic // bs) % 2) == 0)
        ob = jnp.where(ms, lm, 0.0)
        ib = _dot(inv, ob, dn_mm)
        inv = inv - _dot(ib, inv, dn_mm)
        bs *= 2

    merged_uw = _dot(inv, jnp.concat([v_l * beta_h, k_beta * g_fwd], axis=-1), dn_mm)
    u, w = jnp.split(merged_uw, [d_v], axis=-1)
    merged_ws_out = _dot(jnp.concat([w, q_rep * g_fwd], axis=1), state_prev, dn_mm)
    ws, out_upd = jnp.split(merged_ws_out, 2, axis=1)
    u_ws = u - ws
    state_new = _dot(k_rep * g_bwd, u_ws, dn_tn)
    state_out = state_prev * g_last + state_new
    out_qk = _dot(q_l, k_l, dn_kk)
    out_qk = jnp.where(low_m, jnp.repeat(out_qk, v_per_kq, axis=0) * g_map, 0.0)
    out_new = _dot(out_qk, u_ws, dn_mm)
    return out_upd + out_new, state_out


def _run_2d_per_seq_super_tile(
    qkv_slot_ref: jax.Ref,
    b_slot_ref: jax.Ref,
    a_slot_ref: jax.Ref,
    conv_state_in_slot_ref: jax.Ref,
    recurrent_in_slot_ref: jax.Ref,
    out_slot_ref: jax.Ref,
    conv_state_out_slot_ref: jax.Ref,
    recurrent_out_slot_ref: jax.Ref,
    metadata_ref: memory_ref.MetadataRef,
    weights_ref: memory_ref.WeightRefs,
    carry_conv_scratch_ref: jax.Ref,
    carry_recurrent_scratch_ref: jax.Ref,
    *,
    cfg: config.GDNConfig,
    neg_exp_a_log: jax.Array,
    dt_bias_v: jax.Array,
):
    """Super-tiled 2D PER_SEQ kernel body (strict 0-ULP bit-exact vs C=64)."""
    p_id = pl.program_id(0)
    tile_rows = cfg.chunk_size
    c_sz = cfg.sub_chunk_size
    sub_chunks = tile_rows // c_sz
    prev_k = cfg.prev_kernel_size
    dim = cfg.dim_size

    real_sizes, prev_conv, prev_recurrent = vmem_ldst.load_and_select_states(
        metadata_ref=metadata_ref,
        p_id=p_id,
        conv_state_in_slot_ref=conv_state_in_slot_ref,
        recurrent_in_slot_ref=recurrent_in_slot_ref,
        carry_conv_scratch_ref=carry_conv_scratch_ref,
        carry_recurrent_scratch_ref=carry_recurrent_scratch_ref,
        cfg=cfg,
    )
    real_size = real_sizes[0]
    conv_weight_2d = weights_ref.conv.weight[:, 0, :].astype(jnp.float32)
    conv_bias = (
        weights_ref.conv.bias[...].astype(jnp.float32)
        if weights_ref.conv.bias is not None
        else None
    )

    qkv_silu = _conv1d_roll_2d_k4(
        qkv_slot_ref[...], prev_conv[0], conv_weight_2d, conv_bias
    )
    b_all = b_slot_ref[...].astype(jnp.float32)
    a_all = a_slot_ref[...].astype(jnp.float32)

    state_cur = prev_recurrent[0]
    for sc_i in range(sub_chunks):
        r0 = sc_i * c_sz
        r1 = r0 + c_sz
        rsz_i = jnp.clip(real_size - r0, 0, c_sz)
        out_h, state_cur = _gdn_schur_sub_chunk_tpu(
            qkv_silu[r0:r1],
            b_all[r0:r1],
            a_all[r0:r1],
            rsz_i,
            state_cur,
            neg_exp_a_log,
            dt_bias_v,
            cfg,
        )
        out_slot_ref[0, r0:r1] = out_h.astype(out_slot_ref.dtype).swapaxes(0, 1)

    carry_recurrent_scratch_ref[0] = state_cur
    recurrent_out_slot_ref[0, 0] = pltpu.bitcast(
        state_cur.astype(cfg.dtypes.recurrent_state), jnp.uint32
    )

    # Defer conv carry/tail fixup past compute so conv_out never spills across a
    # mid-block @pl.when; cc_s still holds prev_conv here for partial/ckpt tiles.
    tail8 = qkv_slot_ref[tile_rows - 8 : tile_rows].astype(jnp.float32)
    new_conv = jnp.stack(
        [tail8[8 - prev_k + j : 9 - prev_k + j] for j in range(prev_k)], axis=0
    )[None]
    conv_state_out_slot_ref[...] = new_conv[:, None].astype(
        conv_state_out_slot_ref.dtype
    )

    @pl.when(real_size < tile_rows)
    def _update_tail_conv():
        prev_conv_2d = jnp.concatenate(
            [carry_conv_scratch_ref[0, k] for k in range(prev_k)], axis=0
        )
        buf = jnp.concatenate(
            [prev_conv_2d, qkv_slot_ref[...].astype(jnp.float32)], axis=0
        )
        total_rows = prev_k + tile_rows
        pad_rows = (8 - (total_rows % 8)) % 8
        buf_p = jnp.pad(buf, ((0, pad_rows), (0, 0))) if pad_rows > 0 else buf
        iota_t = jax.lax.broadcasted_iota(jnp.int32, (total_rows + pad_rows, dim), 0)
        rows = [
            jnp.sum(
                jnp.where(iota_t == real_size + j, buf_p, 0.0),
                axis=0,
                keepdims=True,
            )
            for j in range(prev_k)
        ]
        tail_conv = jnp.stack(rows, axis=0)[None]
        conv_state_out_slot_ref[...] = tail_conv[:, None].astype(
            conv_state_out_slot_ref.dtype
        )

    carry_conv_scratch_ref[...] = conv_state_out_slot_ref[:, 0].astype(jnp.float32)


_FP8_E4M3_MAX = float(jnp.finfo(jnp.float8_e4m3fn).max)
_INV_FP8_E4M3_MAX = 1.0 / _FP8_E4M3_MAX


def _rmsnorm_gated_epilogue_sub(
    out_h: jax.Array,
    z_bf16: jax.Array,
    norm_w_2d: jax.Array,
    eps: float,
    rsz_sub: jax.Array,
    n_v: int,
    d_v: int,
    *,
    emit_fp8_epilogue: bool = True,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Bit-exact z-gated RMSNorm (+ optional dynamic FP8 quant) for one sub-chunk."""
    n_rows = z_bf16.shape[0]
    inv_d = 1.0 / float(d_v)
    zf = z_bf16.astype(jnp.float32)
    sz = zf * jax.nn.sigmoid(zf)
    y_list = []
    amax = jnp.zeros((n_rows, 1), jnp.float32) if emit_fp8_epilogue else None
    for h in range(n_v):
        xf = out_h[h].astype(jnp.bfloat16).astype(jnp.float32)
        msq = jnp.sum(xf * xf, axis=-1, keepdims=True) * inv_d
        s = h * d_v
        yh = (xf * jax.lax.rsqrt(msq + eps) * norm_w_2d * sz[:, s : s + d_v]).astype(
            jnp.bfloat16
        )
        if amax is not None:
            amax = jnp.maximum(
                amax, jnp.max(jnp.abs(yh.astype(jnp.float32)), axis=-1, keepdims=True)
            )
        y_list.append(yh)
    iota = jax.lax.broadcasted_iota(jnp.int32, (n_rows, 1), 0)
    valid = iota < rsz_sub
    y_bf16 = jnp.concatenate(y_list, axis=-1)
    if not emit_fp8_epilogue:
        return jnp.where(valid, y_bf16, jnp.zeros_like(y_bf16))
    assert amax is not None
    sc = jnp.where(valid, amax * _INV_FP8_E4M3_MAX, 0.0)
    sc = jnp.where(sc == 0.0, 1.0, sc)
    y_2d = jnp.where(valid, y_bf16.astype(jnp.float32), 0.0)
    xq = jnp.clip(y_2d / sc, -_FP8_E4M3_MAX, _FP8_E4M3_MAX).astype(jnp.float8_e4m3fn)
    return xq, sc


def _run_2d_per_seq_super_tile_epi(
    qkv_slot_ref: jax.Ref,
    b_slot_ref: jax.Ref,
    a_slot_ref: jax.Ref,
    conv_state_in_slot_ref: jax.Ref,
    recurrent_in_slot_ref: jax.Ref,
    out_slot_refs: tuple[jax.Ref, ...],
    conv_state_out_slot_ref: jax.Ref,
    recurrent_out_slot_ref: jax.Ref,
    metadata_ref: memory_ref.MetadataRef,
    weights_ref: memory_ref.WeightRefs,
    norm_weight_ref: jax.Ref,
    carry_conv_scratch_ref: jax.Ref,
    carry_recurrent_scratch_ref: jax.Ref,
    *,
    cfg: config.GDNConfig,
    neg_exp_a_log: jax.Array,
    dt_bias_v: jax.Array,
    out_norm_eps: float,
    num_lanes: int,
    emit_fp8_epilogue: bool,
):
    """Super-tiled 2D PER_SEQ body with fused RMSNormGated (+ optional FP8)."""
    p_id = pl.program_id(0)
    tile_rows = cfg.chunk_size
    c_sz = cfg.sub_chunk_size
    sub_chunks = tile_rows // c_sz
    prev_k = cfg.prev_kernel_size
    dim = cfg.dim_size
    v_dim = cfg.v_dim_size

    real_sizes, prev_conv, prev_recurrent = vmem_ldst.load_and_select_states(
        metadata_ref=metadata_ref,
        p_id=p_id,
        conv_state_in_slot_ref=conv_state_in_slot_ref,
        recurrent_in_slot_ref=recurrent_in_slot_ref,
        carry_conv_scratch_ref=carry_conv_scratch_ref,
        carry_recurrent_scratch_ref=carry_recurrent_scratch_ref,
        cfg=cfg,
    )
    real_size = real_sizes[0]
    conv_weight_2d = weights_ref.conv.weight[:, 0, :].astype(jnp.float32)
    conv_bias = (
        weights_ref.conv.bias[...].astype(jnp.float32)
        if weights_ref.conv.bias is not None
        else None
    )
    norm_w_2d = norm_weight_ref[...].astype(jnp.float32).reshape(1, cfg.v_head_dim)

    qkv_silu = _conv1d_roll_2d_k4(
        qkv_slot_ref[:, :dim], prev_conv[0], conv_weight_2d, conv_bias
    )
    b_all = b_slot_ref[...].astype(jnp.float32)
    a_all = a_slot_ref[...].astype(jnp.float32)

    state_cur = prev_recurrent[0]
    use_fast_h2_epi = (
        cfg.fast_prefill_math
        and c_sz >= 16
        and c_sz % 16 == 0
        and cfg.num_v_heads % 8 == 0
    )
    if use_fast_h2_epi:
        out_hs = []
        for sc_i in range(sub_chunks):
            r0 = sc_i * c_sz
            r1 = r0 + c_sz
            rsz_i = jnp.clip(real_size - r0, 0, c_sz)
            out_h, state_cur = compute_gdn.gdn_schur_h2_sub_chunk_tpu(
                qkv_silu[r0:r1],
                b_all[r0:r1],
                a_all[r0:r1],
                rsz_i,
                state_cur,
                neg_exp_a_log,
                dt_bias_v,
                cfg,
            )
            out_hs.append(out_h)
        out_all = jnp.concatenate(out_hs, axis=1) if len(out_hs) > 1 else out_hs[0]
        epi_res = compute_gdn.rmsnorm_gated_epilogue_vec(
            out_all,
            qkv_slot_ref[:, dim : dim + v_dim],
            norm_w_2d,
            out_norm_eps,
            real_size,
            cfg.num_v_heads,
            cfg.v_head_dim,
            emit_fp8_epilogue=emit_fp8_epilogue,
        )
        if emit_fp8_epilogue:
            assert isinstance(epi_res, tuple) and len(out_slot_refs) == 2
            xq, sc_col = epi_res
            out_slot_refs[0][...] = xq
            out_slot_refs[1][...] = jnp.broadcast_to(sc_col, (tile_rows, num_lanes))
        else:
            assert not isinstance(epi_res, tuple) and len(out_slot_refs) == 1
            out_slot_refs[0][...] = epi_res
    else:
        for sc_i in range(sub_chunks):
            r0 = sc_i * c_sz
            r1 = r0 + c_sz
            rsz_i = jnp.clip(real_size - r0, 0, c_sz)
            out_h, state_cur = _gdn_schur_sub_chunk_tpu(
                qkv_silu[r0:r1],
                b_all[r0:r1],
                a_all[r0:r1],
                rsz_i,
                state_cur,
                neg_exp_a_log,
                dt_bias_v,
                cfg,
            )
            epi_res = _rmsnorm_gated_epilogue_sub(
                out_h,
                qkv_slot_ref[r0:r1, dim : dim + v_dim],
                norm_w_2d,
                out_norm_eps,
                rsz_i,
                cfg.num_v_heads,
                cfg.v_head_dim,
                emit_fp8_epilogue=emit_fp8_epilogue,
            )
            if emit_fp8_epilogue:
                assert isinstance(epi_res, tuple) and len(out_slot_refs) == 2
                xq, sc_col = epi_res
                out_slot_refs[0][r0:r1] = xq
                out_slot_refs[1][r0:r1] = jnp.broadcast_to(sc_col, (c_sz, num_lanes))
            else:
                assert not isinstance(epi_res, tuple) and len(out_slot_refs) == 1
                out_slot_refs[0][r0:r1] = epi_res

    carry_recurrent_scratch_ref[0] = state_cur
    recurrent_out_slot_ref[0, 0] = pltpu.bitcast(
        state_cur.astype(cfg.dtypes.recurrent_state), jnp.uint32
    )

    tail8 = qkv_slot_ref[tile_rows - 8 : tile_rows, :dim].astype(jnp.float32)
    new_conv = jnp.stack(
        [tail8[8 - prev_k + j : 9 - prev_k + j] for j in range(prev_k)], axis=0
    )[None]
    conv_state_out_slot_ref[...] = new_conv[:, None].astype(
        conv_state_out_slot_ref.dtype
    )

    @pl.when(real_size < tile_rows)
    def _update_tail_conv():
        prev_conv_2d = jnp.concatenate(
            [carry_conv_scratch_ref[0, k] for k in range(prev_k)], axis=0
        )
        buf = jnp.concatenate(
            [prev_conv_2d, qkv_slot_ref[:, :dim].astype(jnp.float32)], axis=0
        )
        total_rows = prev_k + tile_rows
        pad_rows = (8 - (total_rows % 8)) % 8
        buf_p = jnp.pad(buf, ((0, pad_rows), (0, 0))) if pad_rows > 0 else buf
        iota_t = jax.lax.broadcasted_iota(jnp.int32, (total_rows + pad_rows, dim), 0)
        rows = [
            jnp.sum(
                jnp.where(iota_t == real_size + j, buf_p, 0.0),
                axis=0,
                keepdims=True,
            )
            for j in range(prev_k)
        ]
        tail_conv = jnp.stack(rows, axis=0)[None]
        conv_state_out_slot_ref[...] = tail_conv[:, None].astype(
            conv_state_out_slot_ref.dtype
        )

    carry_conv_scratch_ref[...] = conv_state_out_slot_ref[:, 0].astype(jnp.float32)


def _outer_kernel_epi_impl(
    metadata_ref: memory_ref.MetadataRef,
    qkv_ref: jax.Array,
    b_ref: jax.Array,
    a_ref: jax.Array,
    states_ref: jax.Array | tuple[jax.Array, jax.Array],
    weights_ref: memory_ref.WeightRefs,
    norm_weight_ref: jax.Array,
    out_refs: tuple[jax.Array, ...],
    states_out_ref: jax.Array | tuple[jax.Array, jax.Array],
    carry_conv_scratch_ref: jax.Array,
    carry_recurrent_scratch_ref: jax.Array,
    *,
    cfg: config.GDNConfig,
    out_norm_eps: float,
    num_lanes: int,
    zero_tail_rows: bool,
    emit_fp8_epilogue: bool,
):
    """Shared Pallas outer kernel body for 2D PER_SEQ super-tile with fused epilogue."""
    if cfg.is_shared:
        assert not isinstance(states_ref, tuple)
        assert not isinstance(states_out_ref, tuple)
        conv_state_ref = recurrent_state_ref = states_ref
        conv_state_out_ref = recurrent_state_out_ref = states_out_ref
    else:
        assert len(states_ref) == 2
        assert len(states_out_ref) == 2
        conv_state_ref, recurrent_state_ref = states_ref
        conv_state_out_ref, recurrent_state_out_ref = states_out_ref

    tile_rows = cfg.chunk_size
    v_dim = cfg.v_dim_size
    in_cols = cfg.dim_size + v_dim
    row_align = 32 if emit_fp8_epilogue else 16
    pipeline_mode = pl.Buffered(buffer_count=cfg.num_buffers, use_lookahead=False)
    block_spec_partial = functools.partial(
        pl.BlockSpec,
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i,),
        pipeline_mode=pipeline_mode,
    )
    in_partial = functools.partial(
        memory_ref.In2DBufferedRef.input,
        buffer_count=pipeline_mode.buffer_count,
        use_lookahead=pipeline_mode.use_lookahead,
        cfg=cfg,
        metadata_ref=metadata_ref,
        row_align=row_align,
    )
    out_partial = functools.partial(
        memory_ref.Out2DBufferedRef.output,
        buffer_count=pipeline_mode.buffer_count,
        use_lookahead=pipeline_mode.use_lookahead,
        cfg=cfg,
        metadata_ref=metadata_ref,
        row_align=row_align,
    )
    qkv_alloc = in_partial(
        spec=block_spec_partial(block_shape=(tile_rows, in_cols)),
        dtype_or_type=qkv_ref,
    )
    b_alloc = in_partial(
        spec=block_spec_partial(block_shape=(tile_rows, cfg.aligned_num_v_heads)),
        dtype_or_type=b_ref,
    )
    a_alloc = in_partial(
        spec=block_spec_partial(block_shape=(tile_rows, cfg.aligned_gate_dim)),
        dtype_or_type=a_ref,
    )
    if emit_fp8_epilogue:
        out_allocs: tuple[Any, ...] = (
            out_partial(
                spec=block_spec_partial(block_shape=(tile_rows, v_dim)),
                dtype_or_type=jnp.float8_e4m3fn,
            ),
            out_partial(
                spec=block_spec_partial(block_shape=(tile_rows, num_lanes)),
                dtype_or_type=jnp.float32,
            ),
        )
    else:
        out_allocs = (
            out_partial(
                spec=block_spec_partial(block_shape=(tile_rows, v_dim)),
                dtype_or_type=jnp.bfloat16,
            ),
        )

    conv_shape = (cfg.prev_kernel_size, 1, cfg.dim_size)
    packing = 4 // jnp.dtype(cfg.dtypes.recurrent_state).itemsize
    recurrent_shape = (
        cfg.num_v_heads,
        cfg.kq_head_dim // packing,
        cfg.v_head_dim,
    )
    state_in_partial = functools.partial(
        memory_ref.StateInBufferedRef.input,
        buffer_count=pipeline_mode.buffer_count,
        use_lookahead=pipeline_mode.use_lookahead,
        cfg=cfg,
        metadata_ref=metadata_ref,
    )
    state_out_partial = functools.partial(
        memory_ref.StateOutBufferedRef.output,
        buffer_count=pipeline_mode.buffer_count,
        use_lookahead=pipeline_mode.use_lookahead,
        cfg=cfg,
        metadata_ref=metadata_ref,
    )
    conv_in_alloc = state_in_partial(
        spec=block_spec_partial(block_shape=(1, 1, *conv_shape)),
        dtype_or_type=cfg.dtypes.conv_state,
        offset=cfg.conv_hbm_offset,
    )
    recurrent_in_alloc = state_in_partial(
        spec=block_spec_partial(block_shape=(1, 1, *recurrent_shape)),
        dtype_or_type=jnp.uint32,
        offset=cfg.recurrent_hbm_offset,
    )
    conv_out_alloc = state_out_partial(
        spec=block_spec_partial(block_shape=(1, 1, *conv_shape)),
        dtype_or_type=cfg.dtypes.conv_state,
        offset=cfg.conv_hbm_offset,
    )
    recurrent_out_alloc = state_out_partial(
        spec=block_spec_partial(block_shape=(1, 1, *recurrent_shape)),
        dtype_or_type=jnp.uint32,
        offset=cfg.recurrent_hbm_offset,
    )

    pad_v = cfg.aligned_num_v_heads - cfg.num_v_heads
    a_log_p = jnp.pad(weights_ref.gdn.a_log[...], ((0, pad_v))).reshape(
        1, 1, cfg.aligned_num_v_heads
    )
    neg_exp_a_log = -jnp.exp(a_log_p.astype(jnp.float32))
    dt_bias_v = (
        jnp.pad(weights_ref.gdn.dt_bias[...], ((0, pad_v)))
        .reshape(1, 1, cfg.aligned_num_v_heads)
        .astype(jnp.float32)
    )
    sub_kw = dict(
        cfg=cfg,
        neg_exp_a_log=neg_exp_a_log,
        dt_bias_v=dt_bias_v,
        out_norm_eps=out_norm_eps,
        num_lanes=num_lanes,
        emit_fp8_epilogue=emit_fp8_epilogue,
    )
    if emit_fp8_epilogue:

        def _body(qkv_s, b_s, a_s, ci_s, ri_s, xq_s, sc_s, co_s, ro_s, *scratches):
            return _run_2d_per_seq_super_tile_epi(
                qkv_s,
                b_s,
                a_s,
                ci_s,
                ri_s,
                (xq_s, sc_s),
                co_s,
                ro_s,
                *scratches,
                **sub_kw,
            )

    else:

        def _body(qkv_s, b_s, a_s, ci_s, ri_s, y_s, co_s, ro_s, *scratches):
            return _run_2d_per_seq_super_tile_epi(
                qkv_s, b_s, a_s, ci_s, ri_s, (y_s,), co_s, ro_s, *scratches, **sub_kw
            )

    num_tiles = metadata_ref.num_tiles[...]
    scratches = (
        metadata_ref,
        weights_ref,
        norm_weight_ref,
        carry_conv_scratch_ref,
        carry_recurrent_scratch_ref,
    )
    pipeline_func = pltpu.emit_pipeline(
        body=_body,
        grid=(num_tiles,),
        in_specs=(
            qkv_alloc.spec,
            b_alloc.spec,
            a_alloc.spec,
            conv_in_alloc.spec,
            recurrent_in_alloc.spec,
        ),
        out_specs=(
            *(a.spec for a in out_allocs),
            conv_out_alloc.spec,
            recurrent_out_alloc.spec,
        ),
    )

    @pl.with_scoped(
        allocations=(
            qkv_alloc,
            b_alloc,
            a_alloc,
            conv_in_alloc,
            recurrent_in_alloc,
            *out_allocs,
            conv_out_alloc,
            recurrent_out_alloc,
        ),
    )
    def _run(allocations):
        pipeline_func(
            qkv_ref,
            b_ref,
            a_ref,
            conv_state_ref,
            recurrent_state_ref,
            *out_refs,
            conv_state_out_ref,
            recurrent_state_out_ref,
            scratches=scratches,
            allocations=allocations,
        )

    _run()

    if zero_tail_rows:
        last_p = jnp.maximum(num_tiles - 1, 0)
        end_r = (
            metadata_ref.p_id_to_r_base[last_p, 0]
            + metadata_ref.p_id_to_r_size[last_p, 0]
        )
        valid_rows = jnp.where(num_tiles > 0, end_r, jnp.int32(0))
        valid_chunks = (valid_rows + row_align - 1) // row_align
        total_chunks = cfg.batch_size // row_align

        @pl.when(valid_chunks < total_chunks)
        def _zero_tail():
            chunk_r = row_align
            if emit_fp8_epilogue:
                xq_ref, sc_ref = out_refs

                @pl.with_scoped(
                    zq_buf=pltpu.VMEM((chunk_r, v_dim), jnp.float8_e4m3fn),
                    zs_buf=pltpu.VMEM((chunk_r, num_lanes), jnp.float32),
                    z_sem=pltpu.SemaphoreType.DMA,
                )
                def _fill_zero(zq_buf, zs_buf, z_sem):
                    zq_buf[...] = jnp.zeros(zq_buf.shape, dtype=jnp.float8_e4m3fn)
                    zs_buf[...] = jnp.ones(zs_buf.shape, dtype=jnp.float32)

                    def _cond(ci):
                        return ci < total_chunks

                    def _body_z(ci):
                        pos = ci * chunk_r
                        cp_q = pltpu.make_async_copy(
                            zq_buf, xq_ref.at[pl.ds(pos, chunk_r)], z_sem
                        )
                        cp_q.start()
                        cp_q.wait()
                        cp_s = pltpu.make_async_copy(
                            zs_buf, sc_ref.at[pl.ds(pos, chunk_r)], z_sem
                        )
                        cp_s.start()
                        cp_s.wait()
                        return ci + 1

                    jax.lax.while_loop(_cond, _body_z, valid_chunks)

                _fill_zero()
            else:
                (y_ref,) = out_refs

                @pl.with_scoped(
                    zy_buf=pltpu.VMEM((chunk_r, v_dim), jnp.bfloat16),
                    z_sem=pltpu.SemaphoreType.DMA,
                )
                def _fill_zero(zy_buf, z_sem):
                    zy_buf[...] = jnp.zeros(zy_buf.shape, dtype=jnp.bfloat16)

                    def _cond(ci):
                        return ci < total_chunks

                    def _body_z(ci):
                        pos = ci * chunk_r
                        cp_y = pltpu.make_async_copy(
                            zy_buf, y_ref.at[pl.ds(pos, chunk_r)], z_sem
                        )
                        cp_y.start()
                        cp_y.wait()
                        return ci + 1

                    jax.lax.while_loop(_cond, _body_z, valid_chunks)

                _fill_zero()


def outer_kernel_fp8_epi(
    metadata_ref: memory_ref.MetadataRef,
    qkv_ref: jax.Array,
    b_ref: jax.Array,
    a_ref: jax.Array,
    states_ref: jax.Array | tuple[jax.Array, jax.Array],
    weights_ref: memory_ref.WeightRefs,
    norm_weight_ref: jax.Array,
    xq_ref: jax.Array,
    sc_ref: jax.Array,
    states_out_ref: jax.Array | tuple[jax.Array, jax.Array],
    carry_conv_scratch_ref: jax.Array,
    carry_recurrent_scratch_ref: jax.Array,
    *,
    cfg: config.GDNConfig,
    out_norm_eps: float,
    num_lanes: int,
    zero_tail_rows: bool = True,
):
    """Pallas outer kernel for 2D PER_SEQ super-tile with fused FP8 epilogue."""
    return _outer_kernel_epi_impl(
        metadata_ref,
        qkv_ref,
        b_ref,
        a_ref,
        states_ref,
        weights_ref,
        norm_weight_ref,
        (xq_ref, sc_ref),
        states_out_ref,
        carry_conv_scratch_ref,
        carry_recurrent_scratch_ref,
        cfg=cfg,
        out_norm_eps=out_norm_eps,
        num_lanes=num_lanes,
        zero_tail_rows=zero_tail_rows,
        emit_fp8_epilogue=True,
    )


def outer_kernel_bf16_epi(
    metadata_ref: memory_ref.MetadataRef,
    qkv_ref: jax.Array,
    b_ref: jax.Array,
    a_ref: jax.Array,
    states_ref: jax.Array | tuple[jax.Array, jax.Array],
    weights_ref: memory_ref.WeightRefs,
    norm_weight_ref: jax.Array,
    y_ref: jax.Array,
    states_out_ref: jax.Array | tuple[jax.Array, jax.Array],
    carry_conv_scratch_ref: jax.Array,
    carry_recurrent_scratch_ref: jax.Array,
    *,
    cfg: config.GDNConfig,
    out_norm_eps: float,
    num_lanes: int,
    zero_tail_rows: bool = True,
):
    """Pallas outer kernel for 2D PER_SEQ super-tile with fused BF16 epilogue."""
    return _outer_kernel_epi_impl(
        metadata_ref,
        qkv_ref,
        b_ref,
        a_ref,
        states_ref,
        weights_ref,
        norm_weight_ref,
        (y_ref,),
        states_out_ref,
        carry_conv_scratch_ref,
        carry_recurrent_scratch_ref,
        cfg=cfg,
        out_norm_eps=out_norm_eps,
        num_lanes=num_lanes,
        zero_tail_rows=zero_tail_rows,
        emit_fp8_epilogue=False,
    )


def _unpack_2d_to_compact(
    arr_2d: jax.Array, seq_tile_size: int, chunk_size: int
) -> jax.Array:
    """Unpack [seq_tile_size * chunk_size, dim] 2D VREG to [seq, chunk, 1, dim]."""
    return jnp.stack(
        [
            jnp.stack(
                [
                    arr_2d[s * chunk_size + t : s * chunk_size + t + 1]
                    for t in range(chunk_size)
                ],
                axis=0,
            )
            for s in range(seq_tile_size)
        ],
        axis=0,
    )


def _slice_compact_heads(
    arr: jax.Array, num_heads: int, head_dim: int, dim_offset: int = 0
) -> jax.Array:
    """Slice [seq, chunk, 1, cols] VREG into [seq, num_heads, chunk, 1, head_dim]."""
    return jnp.stack(
        [
            arr[..., dim_offset + h * head_dim : dim_offset + (h + 1) * head_dim]
            for h in range(num_heads)
        ],
        axis=1,
    )


def inner_kernel(
    # Inputs.
    qkv_slot_ref: jax.Ref,  # [seq, chunk, 1, dim_size]
    b_slot_ref: jax.Ref,  # [seq, chunk, 1, num_v_heads]
    a_slot_ref: jax.Ref,  # [seq, chunk, 1, num_v_heads]
    conv_state_in_slot_ref: jax.Ref,  # [seq, 1, prev_kernel_size, 1, dim_size]
    recurrent_in_slot_ref: jax.Ref,  # [seq, 1, num_v_heads, kq_head, v_head]
    # Outputs.
    out_slot_ref: jax.Ref,  # [seq, chunk, num_v_heads, v_head]
    conv_state_out_slot_ref: jax.Ref,  # [seq, window, prev_kernel_size, 1, dim]
    recurrent_out_slot_ref: jax.Ref | None,  # [seq, window, num_v_heads, kq, v]
    # Scratches.
    metadata_ref: memory_ref.MetadataRef,
    weights_ref: memory_ref.WeightRefs,
    carry_conv_scratch_ref: jax.Ref | None,
    carry_recurrent_scratch_ref: jax.Ref | None,
    *,
    cfg: config.GDNConfig,
    p_id: jax.Array | None = None,
    on_step_state_fn: (
        Callable[[jax.Array, memory_ref.MetadataRef, int, jax.Array], None] | None
    ) = None,
):
    """Orchestrates computation of Conv1D and GDN for a single tile.

    This kernel acts as a facade adhering to strict separation of concerns. It
    operates VMEM reference without knowledge on DMA logic. Furthermore, the
    kernel invokes vmem_ldst to pre-processes data needed for compute and
    invokes compute_conv1d and compute_gdn for actual compute.

    Args:
        qkv_slot_ref: qkv VMEM ref that stores data loaded from HBM.
        b_slot_ref: b VMEM ref that stores data loaded from HBM.
        a_slot_ref: a VMEM ref that stores data loaded from HBM.
        conv_state_in_slot_ref: Convolution state VMEM ref loaded from HBM.
        recurrent_in_slot_ref: Recurrent state VMEM ref loaded from HBM.
        out_slot_ref: Output VMEM ref that will be used for VMEM to HBM write.
        conv_state_out_slot_ref: Convolution state VMEM ref written to HBM.
        recurrent_out_slot_ref: Recurrent state VMEM ref written to HBM.
        metadata_ref: Metadata reference containing grid and sequence mappings.
        weights_ref: Weight references for Conv1D and GDN in VMEM.
        carry_conv_scratch_ref: Optional VMEM scratch reference for inter-tile
            convolution carry.
        carry_recurrent_scratch_ref: Optional VMEM scratch reference for inter-tile
            recurrent state carry.
        cfg: GDN configuration object.
        p_id: Optional explicit tile index. Communication-fused outer kernels
            pass their global compute-tile index because their surrounding
            pipeline owns the Pallas program id.
    """

    if p_id is None:
        p_id = pl.program_id(0)

    # Prepare states.
    real_sizes, prev_conv, prev_recurrent = vmem_ldst.load_and_select_states(
        metadata_ref=metadata_ref,
        p_id=p_id,
        conv_state_in_slot_ref=conv_state_in_slot_ref,
        recurrent_in_slot_ref=recurrent_in_slot_ref,
        carry_conv_scratch_ref=carry_conv_scratch_ref,
        carry_recurrent_scratch_ref=carry_recurrent_scratch_ref,
        cfg=cfg,
    )

    # Prepare conv1d weights.
    conv_weight = weights_ref.conv.weight[...].astype(jnp.float32)
    conv_bias = None
    if weights_ref.conv.bias is not None:
        conv_bias = weights_ref.conv.bias[...].astype(jnp.float32)

    # Prepare gdn weights.
    if cfg.is_kda:
        # KDA reshapes these per (head, channel) rather than padding out to
        # a lane multiple over heads.
        a_log = weights_ref.gdn.a_log[...]
        dt_bias = weights_ref.gdn.dt_bias[...]
    else:
        padding_size = cfg.aligned_num_v_heads - cfg.num_v_heads
        a_log = jnp.pad(weights_ref.gdn.a_log[...], ((0, padding_size)))
        dt_bias = jnp.pad(weights_ref.gdn.dt_bias[...], ((0, padding_size)))

    if cfg.use_2d_act and cfg.mode == config.GDNMode.PER_SEQ:
        q_large, k_large, v_large, b_large, a_large = _run_2d_conv1d_and_load_large(
            qkv_slot_ref=qkv_slot_ref,
            b_slot_ref=b_slot_ref,
            a_slot_ref=a_slot_ref,
            prev_conv=prev_conv,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            conv_state_out_slot_ref=conv_state_out_slot_ref,
            carry_conv_scratch_ref=carry_conv_scratch_ref,
            metadata_ref=metadata_ref,
            p_id=p_id,
            real_sizes=real_sizes,
            cfg=cfg,
        )
        out, new_recurrent_state = compute_gdn.chunked_gdn(
            q_large=q_large,
            k_large=k_large,
            v_large=v_large,
            b_large=b_large,
            a_large=a_large,
            state_prev=prev_recurrent,
            a_log=a_log,
            dt_bias=dt_bias,
            cfg=cfg,
            real_sizes=real_sizes,
        )
    else:
        # Step 1: Conv1D.
        # NOTE: Conv1D requires performing sliding window where inputs are slided
        # across rows. If typical 2D layout was used, multiple rows are stored in a
        # single register which necessitate costly shuffling for every sliding.
        # Therefore, it is extremely important to leverage compact layout that
        # ensures 1 register only stores data from 1 row.
        qkv_in_compact = qkv_slot_ref[...].astype(jnp.float32)
        if cfg.use_2d_act:
            qkv_in_compact = _unpack_2d_to_compact(
                qkv_in_compact, cfg.seq_tile_size, cfg.chunk_size
            )
        qkv_in_compact = jnp.concat([prev_conv, qkv_in_compact], axis=1)

        qkv_out_compact, new_conv_state = compute_conv1d.causal_conv1d(
            real_sizes=real_sizes,
            lhs=qkv_in_compact,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            cfg=cfg,
        )

        conv_state_out_slot_ref[...] = new_conv_state.astype(
            conv_state_out_slot_ref.dtype
        )
        if carry_conv_scratch_ref is not None:
            # The next tile resumes from the state after this tile's last token,
            # which is the final checkpoint.
            carry_conv_scratch_ref[...] = new_conv_state[:, -1]

        # Apply activation function.
        qkv_out_compact = jax.nn.silu(qkv_out_compact)

        # Step 2: GDN.
        # NOTE: Ideally, we want to move this branching logic into gdn.py. However,
        # load_activation_as_compact and load_activation_as_large leverages vmem ldst.
        # Passing refs into gdn.py breaks strict separation of concerns.
        if cfg.use_recurrent:
            recurrent_fn = (
                compute_kda.recurrent_kda if cfg.is_kda else compute_gdn.recurrent_gdn
            )
            if cfg.use_2d_act:
                k_offset = cfg.num_kq_heads * cfg.kq_head_dim
                v_offset = 2 * k_offset
                q_compact = _slice_compact_heads(
                    qkv_out_compact, cfg.num_kq_heads, cfg.kq_head_dim
                )
                k_compact = _slice_compact_heads(
                    qkv_out_compact, cfg.num_kq_heads, cfg.kq_head_dim, k_offset
                )
                v_compact = _slice_compact_heads(
                    qkv_out_compact, cfg.num_v_heads, cfg.v_head_dim, v_offset
                )
                b_compact = jnp.expand_dims(
                    _unpack_2d_to_compact(
                        b_slot_ref[...].astype(jnp.float32),
                        cfg.seq_tile_size,
                        cfg.chunk_size,
                    ),
                    axis=1,
                )
                a_compact = jnp.expand_dims(
                    _unpack_2d_to_compact(
                        a_slot_ref[...].astype(jnp.float32),
                        cfg.seq_tile_size,
                        cfg.chunk_size,
                    ),
                    axis=1,
                )
            else:
                q_compact, k_compact, v_compact, b_compact, a_compact = (
                    vmem_ldst.load_activation_as_compact(
                        qkv_vreg=qkv_out_compact,
                        qkv_vmem_ref=qkv_slot_ref,
                        b_vmem_ref=b_slot_ref,
                        a_vmem_ref=a_slot_ref,
                        cfgs=cfg,
                    )
                )

            step_cb = (
                functools.partial(on_step_state_fn, p_id, metadata_ref)
                if on_step_state_fn is not None and not cfg.is_kda
                else None
            )
            rec_kwargs = {"on_step_state": step_cb} if step_cb is not None else {}
            out, new_recurrent_state = recurrent_fn(
                q_compact=q_compact,
                k_compact=k_compact,
                v_compact=v_compact,
                b_compact=b_compact,
                a_compact=a_compact,
                state_prev=prev_recurrent,
                a_log=a_log,
                dt_bias=dt_bias,
                cfg=cfg,
                real_sizes=real_sizes,
                **rec_kwargs,
            )

        else:
            chunked_fn = (
                compute_kda.chunked_kda if cfg.is_kda else compute_gdn.chunked_gdn
            )
            q_large, k_large, v_large, b_large, a_large = (
                vmem_ldst.load_activation_as_large(
                    qkv_vreg=qkv_out_compact,
                    qkv_vmem_ref=qkv_slot_ref,
                    b_vmem_ref=b_slot_ref,
                    a_vmem_ref=a_slot_ref,
                    cfgs=cfg,
                )
            )

            out, new_recurrent_state = chunked_fn(
                q_large=q_large,
                k_large=k_large,
                v_large=v_large,
                b_large=b_large,
                a_large=a_large,
                state_prev=prev_recurrent,
                a_log=a_log,
                dt_bias=dt_bias,
                cfg=cfg,
                real_sizes=real_sizes,
            )

    # Store output and recurrent to vmem.
    out_slot_ref[...] = out.astype(out_slot_ref.dtype)
    # Round to the state dtype, then pack into the uint32 window.
    if recurrent_out_slot_ref is not None:
        assert new_recurrent_state is not None
        recurrent_out_slot_ref[...] = pltpu.bitcast(
            new_recurrent_state.astype(cfg.dtypes.recurrent_state), jnp.uint32
        )

    if carry_recurrent_scratch_ref is not None:
        assert new_recurrent_state is not None
        carry_recurrent_scratch_ref[...] = new_recurrent_state[:, -1]


def outer_kernel(
    # Inputs.
    metadata_ref: memory_ref.MetadataRef,
    qkv_ref: jax.Array,
    b_ref: jax.Array,
    a_ref: jax.Array,
    states_ref: jax.Array | tuple[jax.Array, jax.Array],
    _: jax.Array,
    weights_ref: memory_ref.WeightRefs,
    # Outputs.
    out_ref: jax.Array,
    states_out_ref: jax.Array | tuple[jax.Array, jax.Array],
    # Scratches.
    carry_conv_scratch_ref: jax.Array | None,
    carry_recurrent_scratch_ref: jax.Array | None,
    rec_stage_ref: jax.Array | None = None,
    pending_cnt_ref: jax.Array | None = None,
    sem_stream: Any | None = None,
    *,
    cfg: config.GDNConfig,
    zero_tail_rows: bool = False,
):
    """Setup memory allocations and emit pipeline for running inner_kernel."""
    if cfg.is_shared:
        # One pool row holds both regions; they are told apart by their
        # granule offset, which `create_allocs` derives from this ref.
        assert not isinstance(states_ref, tuple)
        assert not isinstance(states_out_ref, tuple)
        conv_state_ref = recurrent_state_ref = states_ref
        conv_state_out_ref = recurrent_state_out_ref = states_out_ref
    else:
        assert len(states_ref) == 2
        assert len(states_out_ref) == 2
        conv_state_ref, recurrent_state_ref = states_ref
        conv_state_out_ref, recurrent_state_out_ref = states_out_ref

    (
        qkv_alloc,
        b_alloc,
        a_alloc,
        conv_in_alloc,
        recurrent_in_alloc,
        out_alloc,
        conv_out_alloc,
        recurrent_out_alloc,
    ) = memory_ref.create_allocs(
        metadata_ref=metadata_ref,
        qkv_ref=qkv_ref,
        b_ref=b_ref,
        a_ref=a_ref,
        out_ref=out_ref,
        conv_state_ref=conv_state_ref,
        recurrent_state_ref=recurrent_state_ref,
        cfg=cfg,
    )
    num_tiles = metadata_ref.num_tiles[...]
    scratches = (
        metadata_ref,
        weights_ref,
        carry_conv_scratch_ref,
        carry_recurrent_scratch_ref,
    )
    state_allocs = (conv_in_alloc, recurrent_in_alloc)

    if cfg.use_streaming_ckpt:
        assert rec_stage_ref is not None
        assert pending_cnt_ref is not None
        assert sem_stream is not None
        for c in range(cfg.window_size):
            pending_cnt_ref[c] = jnp.int32(0)

        granule_width = memory_ref.get_granule_width(recurrent_state_out_ref, cfg)
        hbm_pool_view = memory_ref.granule_view(
            recurrent_state_out_ref, recurrent_state_out_ref.shape[:1], granule_width
        )
        stage_view = memory_ref.granule_view(
            rec_stage_ref, rec_stage_ref.shape[:3], granule_width
        )
        num_granules = stage_view.shape[3]

        def stream_step_state(
            p_id: jax.Array,
            m_ref: memory_ref.MetadataRef,
            ckpt_idx: int,
            state: jax.Array,
        ) -> None:
            # Wait only if a previous tile already issued DMAs on this step slot.
            @pl.when(p_id > 0)
            def _wait_prev_tile():
                cnt = pending_cnt_ref[ckpt_idx]

                @pl.when(cnt > 0)
                def _w():
                    wait_ref = stage_view.at[ckpt_idx, pl.ds(0, cnt), 0]
                    pltpu.make_async_copy(
                        wait_ref, wait_ref, sem_stream.at[ckpt_idx]
                    ).wait()

            rec_stage_ref.at[ckpt_idx, :, 0][...] = pltpu.bitcast(
                state.astype(cfg.dtypes.recurrent_state), jnp.uint32
            )
            issued = jnp.int32(0)
            for idx in range(cfg.seq_tile_size):
                is_last_tile = m_ref.p_id_is_last_tile[p_id, idx]
                s_idx = m_ref.p_id_to_s_idx[p_id, idx]
                r_size = m_ref.p_id_to_r_size[p_id, idx]
                should_write = jnp.logical_and(
                    is_last_tile, ckpt_idx < jnp.minimum(r_size, cfg.window_size)
                )
                dma_size = jnp.where(should_write, 1, 0)
                state_idx = memory_ref.ckpt_state_idx(m_ref, s_idx, ckpt_idx)
                pltpu.make_async_copy(
                    stage_view.at[ckpt_idx, pl.ds(idx, dma_size), 0],
                    hbm_pool_view.at[
                        pl.ds(state_idx, dma_size),
                        pl.ds(cfg.recurrent_hbm_offset, num_granules),
                    ],
                    sem_stream.at[ckpt_idx],
                ).start()
                issued += dma_size
            pending_cnt_ref[ckpt_idx] = issued

        def _streaming_body(
            qkv_s, b_s, a_s, ci_s, ri_s, out_s, co_s, m_r, w_r, cc_s, cr_s
        ):
            inner_kernel(
                qkv_s,
                b_s,
                a_s,
                ci_s,
                ri_s,
                out_s,
                co_s,
                None,
                m_r,
                w_r,
                cc_s,
                cr_s,
                cfg=cfg,
                on_step_state_fn=stream_step_state,
            )

        body = _streaming_body
        out_allocs = (out_alloc, conv_out_alloc)
        state_out_args = (conv_state_out_ref,)
    elif (
        cfg.use_2d_act and cfg.mode == config.GDNMode.PER_SEQ and cfg.sub_chunk_size > 0
    ):
        pad_v = cfg.aligned_num_v_heads - cfg.num_v_heads
        a_log_p = jnp.pad(weights_ref.gdn.a_log[...], ((0, pad_v))).reshape(
            1, 1, cfg.aligned_num_v_heads
        )
        neg_exp_a_log = -jnp.exp(a_log_p.astype(jnp.float32))
        dt_bias_v = (
            jnp.pad(weights_ref.gdn.dt_bias[...], ((0, pad_v)))
            .reshape(1, 1, cfg.aligned_num_v_heads)
            .astype(jnp.float32)
        )
        body = functools.partial(
            _run_2d_per_seq_super_tile,
            cfg=cfg,
            neg_exp_a_log=neg_exp_a_log,
            dt_bias_v=dt_bias_v,
        )
        out_allocs = (out_alloc, conv_out_alloc, recurrent_out_alloc)
        state_out_args = (conv_state_out_ref, recurrent_state_out_ref)
    else:
        body = functools.partial(inner_kernel, cfg=cfg)
        out_allocs = (out_alloc, conv_out_alloc, recurrent_out_alloc)
        state_out_args = (conv_state_out_ref, recurrent_state_out_ref)

    pipeline_func = pltpu.emit_pipeline(
        body=body,
        grid=(num_tiles,),
        in_specs=(
            qkv_alloc.spec,
            b_alloc.spec,
            a_alloc.spec,
            *(alloc.spec for alloc in state_allocs),
        ),
        out_specs=tuple(alloc.spec for alloc in out_allocs),
    )

    @pl.with_scoped(
        allocations=(
            qkv_alloc,
            b_alloc,
            a_alloc,
            *state_allocs,
            *out_allocs,
        ),
    )
    def _run(allocations):
        pipeline_func(
            qkv_ref,
            b_ref,
            a_ref,
            conv_state_ref,
            recurrent_state_ref,
            out_ref,
            *state_out_args,
            scratches=scratches,
            allocations=allocations,
        )

    _run()

    if cfg.use_streaming_ckpt:
        for c in range(cfg.window_size):
            cnt = pending_cnt_ref[c]

            @pl.when(cnt > 0)
            def _drain(slot=c, n=cnt):
                wait_ref = stage_view.at[slot, pl.ds(0, n), 0]
                pltpu.make_async_copy(wait_ref, wait_ref, sem_stream.at[slot]).wait()

    if zero_tail_rows:
        last_p = jnp.maximum(num_tiles - 1, 0)
        valid_rows = jnp.int32(0)
        out_r_base = (
            metadata_ref.p_id_to_out_r_base
            if metadata_ref.p_id_to_out_r_base is not None
            else metadata_ref.p_id_to_r_base
        )
        for idx in range(cfg.seq_tile_size):
            end_r = out_r_base[last_p, idx] + metadata_ref.p_id_to_r_size[last_p, idx]
            valid_rows = jnp.maximum(valid_rows, end_r)
        valid_rows = jnp.where(num_tiles > 0, valid_rows, jnp.int32(0))

        @pl.when(valid_rows < cfg.batch_size)
        def _zero_tail():
            chunk_r = min(16, cfg.batch_size)

            @pl.with_scoped(
                z_buf=pltpu.VMEM(
                    (chunk_r, cfg.num_v_heads, cfg.v_head_dim), cfg.dtypes.act_out
                ),
                z_sem=pltpu.SemaphoreType.DMA,
            )
            def _fill_zero(z_buf, z_sem):
                z_buf[...] = jnp.zeros(z_buf.shape, dtype=cfg.dtypes.act_out)

                def _cond(pos):
                    return pos < cfg.batch_size

                def _body(pos):
                    n = jnp.minimum(chunk_r, cfg.batch_size - pos)
                    cp = pltpu.make_async_copy(
                        z_buf.at[pl.ds(0, n)],
                        out_ref.at[pl.ds(pos, n)],
                        z_sem,
                    )
                    cp.start()
                    cp.wait()
                    return pos + n

                jax.lax.while_loop(_cond, _body, valid_rows)

            _fill_zero()


def _shift_bf16_tile_rows(
    src_ref: jax.Ref,
    rem: jax.Array,
    tmp_ref: jax.Ref,
    in_rows: int,
    n8: int,
) -> None:
    """Shift a `(tile_rows + 16, cols)` bf16 VMEM tile up by `rem in [0, 15]`."""

    @pl.when((rem & 8) != 0)
    def _s8():
        tmp_ref[...] = src_ref[8:in_rows]

    @pl.when((rem & 8) == 0)
    def _ns8():
        tmp_ref[...] = src_ref[0:n8]

    @pl.when((rem & 4) != 0)
    def _s4():
        tmp_ref[...] = pltpu.roll(tmp_ref[...], n8 - 4, axis=0)

    @pl.when((rem & 2) != 0)
    def _s2():
        tmp_ref[...] = pltpu.roll(tmp_ref[...], n8 - 2, axis=0)

    @pl.when((rem & 1) != 0)
    def _s1():
        tmp_ref[...] = pltpu.roll(tmp_ref[...], n8 - 1, axis=0)


def _pack_per_seq_qba_2d(
    qkv: jax.Array,
    b_pad: jax.Array,
    a_pad: jax.Array,
    packed_meta: memory_ref.MetadataRef,
    *,
    dim: int,
    tile_rows: int,
    out_rows: int,
    vmem_limit_bytes: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pack unaligned PER_SEQ tiles into 16-row-aligned 2-D bf16 buffers.

    Reads only the `num_tiles` active prefill tiles from `(qkv, b_pad, a_pad)`
    using double-buffered HBM<->VMEM DMAs and conditional bit-exact row shifts
    (0 rolls for `rem in {0, 8}`, 1 roll for `rem in {4, 12}`), writing them
    at `packed_meta.p_id_to_r_base` (16-row aligned). `OutBufferedRef` still
    writes directly to `packed_meta.p_id_to_out_r_base`, so no output unpack
    copy is needed.
    """
    ar = 16
    in_rows = tile_rows + ar
    n8 = tile_rows + 8
    aligned_v = b_pad.shape[1]
    aligned_g = a_pad.shape[1]
    use_col_slice = qkv.shape[1] > dim
    assert packed_meta.p_id_to_out_r_base is not None
    orig_rbase = packed_meta.p_id_to_out_r_base.data.astype(jnp.int32)
    dst_rbase = packed_meta.p_id_to_r_base.data.astype(jnp.int32)
    dsize = packed_meta.p_id_to_r_size.data.astype(jnp.int32)
    ntiles_1d = packed_meta.num_tiles.astype(jnp.int32).reshape((1,))

    def _kernel(
        q_ref,
        b_ref,
        a_ref,
        rb_ref,
        dst_ref,
        ds_ref,
        nt_ref,
        qo_ref,
        bo_ref,
        ao_ref,
    ):
        nt = nt_ref[0]
        m_in = q_ref.shape[0]

        @pl.when(nt > 0)
        def _has_work():
            @pl.with_scoped(
                qi=pltpu.VMEM((2, in_rows, dim), jnp.bfloat16),
                qo=pltpu.VMEM((2, tile_rows, dim), jnp.bfloat16),
                qt=pltpu.VMEM((n8, dim), jnp.bfloat16),
                bi=pltpu.VMEM((2, in_rows, aligned_v), jnp.bfloat16),
                bo=pltpu.VMEM((2, tile_rows, aligned_v), jnp.bfloat16),
                bt=pltpu.VMEM((n8, aligned_v), jnp.bfloat16),
                ai=pltpu.VMEM((2, in_rows, aligned_g), jnp.bfloat16),
                ao=pltpu.VMEM((2, tile_rows, aligned_g), jnp.bfloat16),
                at=pltpu.VMEM((n8, aligned_g), jnp.bfloat16),
                si=pltpu.SemaphoreType.DMA((2,)),
                so=pltpu.SemaphoreType.DMA((2,)),
            )
            def _run(qi, qo, qt, bi, bo, bt, ai, ao, at, si, so):
                def _dma_in_bounds(t):
                    rb = rb_ref[t]
                    ds = ds_ref[t]
                    rf = (rb // ar) * ar
                    rem = rb - rf
                    want = ((rem + ds + ar - 1) // ar) * ar
                    return rf, jnp.minimum(want, m_in - rf)

                def _out_sz(t):
                    ds = ds_ref[t]
                    return ((ds + ar - 1) // ar) * ar

                def _start_in(t):
                    s = t & 1
                    rf, sz = _dma_in_bounds(t)
                    q_src = (
                        q_ref.at[pl.ds(rf, sz), pl.ds(0, dim)]
                        if use_col_slice
                        else q_ref.at[pl.ds(rf, sz)]
                    )
                    pltpu.make_async_copy(
                        q_src, qi.at[s, pl.ds(0, sz)], si.at[s]
                    ).start()
                    pltpu.make_async_copy(
                        b_ref.at[pl.ds(rf, sz)], bi.at[s, pl.ds(0, sz)], si.at[s]
                    ).start()
                    pltpu.make_async_copy(
                        a_ref.at[pl.ds(rf, sz)], ai.at[s, pl.ds(0, sz)], si.at[s]
                    ).start()

                def _wait_in(t):
                    s = t & 1
                    _, sz = _dma_in_bounds(t)
                    pltpu.make_async_copy(
                        qi.at[s, pl.ds(0, sz)], qi.at[s, pl.ds(0, sz)], si.at[s]
                    ).wait()
                    pltpu.make_async_copy(
                        bi.at[s, pl.ds(0, sz)], bi.at[s, pl.ds(0, sz)], si.at[s]
                    ).wait()
                    pltpu.make_async_copy(
                        ai.at[s, pl.ds(0, sz)], ai.at[s, pl.ds(0, sz)], si.at[s]
                    ).wait()

                def _wait_out(t):
                    s = t & 1
                    oz = _out_sz(t)
                    pltpu.make_async_copy(
                        qo.at[s, pl.ds(0, oz)], qo.at[s, pl.ds(0, oz)], so.at[s]
                    ).wait()
                    pltpu.make_async_copy(
                        bo.at[s, pl.ds(0, oz)], bo.at[s, pl.ds(0, oz)], so.at[s]
                    ).wait()
                    pltpu.make_async_copy(
                        ao.at[s, pl.ds(0, oz)], ao.at[s, pl.ds(0, oz)], so.at[s]
                    ).wait()

                _start_in(jnp.int32(0))

                def _body(t, _):
                    s = t & 1

                    @pl.when(t + 1 < nt)
                    def _prefetch():
                        _start_in(t + 1)

                    _wait_in(t)

                    @pl.when(t >= 2)
                    def _drain_prev():
                        _wait_out(t - 2)

                    rem = rb_ref[t] & (ar - 1)
                    oz = _out_sz(t)
                    dr = (dst_ref[t] // ar) * ar

                    @pl.when(rem == 0)
                    def _aligned():
                        qo.at[s][...] = qi[s, 0:tile_rows]
                        bo.at[s][...] = bi[s, 0:tile_rows]
                        ao.at[s][...] = ai[s, 0:tile_rows]

                    @pl.when(rem != 0)
                    def _unaligned():
                        _shift_bf16_tile_rows(qi.at[s], rem, qt, in_rows, n8)
                        qo.at[s][...] = qt[0:tile_rows]
                        _shift_bf16_tile_rows(bi.at[s], rem, bt, in_rows, n8)
                        bo.at[s][...] = bt[0:tile_rows]
                        _shift_bf16_tile_rows(ai.at[s], rem, at, in_rows, n8)
                        ao.at[s][...] = at[0:tile_rows]

                    pltpu.make_async_copy(
                        qo.at[s, pl.ds(0, oz)],
                        qo_ref.at[pl.ds(dr, oz)],
                        so.at[s],
                    ).start()
                    pltpu.make_async_copy(
                        bo.at[s, pl.ds(0, oz)],
                        bo_ref.at[pl.ds(dr, oz)],
                        so.at[s],
                    ).start()
                    pltpu.make_async_copy(
                        ao.at[s, pl.ds(0, oz)],
                        ao_ref.at[pl.ds(dr, oz)],
                        so.at[s],
                    ).start()
                    return None

                jax.lax.fori_loop(0, nt, _body, None)

                @pl.when(nt >= 2)
                def _drain_penultimate():
                    _wait_out(nt - 2)

                _wait_out(nt - 1)

            _run()

    hbm_s = pl.BlockSpec(memory_space=pltpu.HBM)
    smem_s = pl.BlockSpec(memory_space=pltpu.SMEM)
    return pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((out_rows, dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((out_rows, aligned_v), jnp.bfloat16),
            jax.ShapeDtypeStruct((out_rows, aligned_g), jnp.bfloat16),
        ),
        in_specs=(hbm_s, hbm_s, hbm_s, smem_s, smem_s, smem_s, smem_s),
        out_specs=(hbm_s, hbm_s, hbm_s),
        grid=(),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True, vmem_limit_bytes=vmem_limit_bytes
        ),
        name=f"pack_per_seq_qba_2d_t{tile_rows}",
    )(qkv, b_pad, a_pad, orig_rbase, dst_rbase, dsize, ntiles_1d)


@dataclasses.dataclass(frozen=True)
class _UnalignedRefBox:
    """Hashable static wrapper for pre-allocated Pallas scoped Refs."""

    ref: Any


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class _UnalignedIn2DBufferedRef(memory_ref.BaseBufferedRef):
    """Buffered input ref reading unaligned 2D [T, D] slices via VMEM shift."""

    raw_ref: _UnalignedRefBox = dataclasses.field(metadata=dict(static=True))
    row_align: int = dataclasses.field(default=16, metadata=dict(static=True))

    def copy_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None and self.window_ref is not None
        slot = self.current_copy_in_slot
        sem = self.sem_recvs.at[slot]
        p_id = grid_indices[0]
        r_base = self.metadata_ref.p_id_to_r_base[p_id, 0]
        ds = self.metadata_ref.p_id_to_r_size[p_id, 0]
        ar = self.row_align
        rf = (r_base // ar) * ar
        rem = r_base - rf
        want = ((rem + ds + ar - 1) // ar) * ar
        sz = jnp.minimum(want, src_ref.shape[0] - rf)
        cols = self.window_ref.shape[-1]
        use_col_slice = src_ref.shape[1] > cols
        src_slice = (
            src_ref.at[pl.ds(rf, sz), pl.ds(0, cols)]
            if use_col_slice
            else src_ref.at[pl.ds(rf, sz)]
        )
        pltpu.make_async_copy(
            src_slice, self.raw_ref.ref.at[slot, pl.ds(0, sz)], sem
        ).start()

    def wait_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None and self.window_ref is not None
        slot = self.current_wait_in_slot
        sem = self.sem_recvs.at[slot]
        p_id = grid_indices[0]
        r_base = self.metadata_ref.p_id_to_r_base[p_id, 0]
        ds = self.metadata_ref.p_id_to_r_size[p_id, 0]
        ar = self.row_align
        rf = (r_base // ar) * ar
        rem = r_base - rf
        want = ((rem + ds + ar - 1) // ar) * ar
        sz = jnp.minimum(want, src_ref.shape[0] - rf)
        w = self.raw_ref.ref.at[slot, pl.ds(0, sz)]
        pltpu.make_async_copy(w, w, sem).wait()

        tile_rows = self.window_ref.shape[1]
        in_rows = self.raw_ref.ref.shape[1]
        win = self.window_ref.at[slot]
        raw = self.raw_ref.ref.at[slot]

        @pl.when(rem == 0)
        def _r0():
            win[...] = raw[0:tile_rows]

        @pl.when(rem == 8)
        def _r8():
            win[...] = raw[8 : tile_rows + 8]

        @pl.when(jnp.logical_and(rem != 0, rem != 8))
        def _rother():
            @pl.when((rem & 8) != 0)
            def _s8():
                raw[...] = pltpu.roll(raw[...], in_rows - 8, axis=0)

            @pl.when((rem & 4) != 0)
            def _s4():
                raw[...] = pltpu.roll(raw[...], in_rows - 4, axis=0)

            @pl.when((rem & 2) != 0)
            def _s2():
                raw[...] = pltpu.roll(raw[...], in_rows - 2, axis=0)

            @pl.when((rem & 1) != 0)
            def _s1():
                raw[...] = pltpu.roll(raw[...], in_rows - 1, axis=0)

            win[...] = raw[0:tile_rows]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class _UnalignedOut2DBufferedRef(memory_ref.BaseBufferedRef):
    """Buffered output ref writing unaligned 2D [T, D] slices via carry DMA."""

    aligned_out_ref: _UnalignedRefBox = dataclasses.field(metadata=dict(static=True))
    carry_ref: _UnalignedRefBox = dataclasses.field(metadata=dict(static=True))
    head_ref: _UnalignedRefBox = dataclasses.field(metadata=dict(static=True))
    carry_smem: _UnalignedRefBox = dataclasses.field(metadata=dict(static=True))
    rmw_sem: _UnalignedRefBox = dataclasses.field(metadata=dict(static=True))
    row_align: int = dataclasses.field(default=16, metadata=dict(static=True))

    def _rmw_flush(self, dst_ref: jax.Ref, c_rf: jax.Array, c_val: jax.Array):
        ar = self.row_align
        v_dim = self.window_ref.shape[-1]
        iota_ar = jax.lax.broadcasted_iota(jnp.int32, (ar, v_dim), 0)
        c_rf_al = (c_rf // ar) * ar
        head_ref = self.head_ref.ref
        carry_ref = self.carry_ref.ref
        rmw_sem = self.rmw_sem.ref
        cp_r = pltpu.make_async_copy(dst_ref.at[pl.ds(c_rf_al, ar)], head_ref, rmw_sem)
        cp_r.start()
        cp_r.wait()
        head_ref[...] = jnp.where(iota_ar < c_val, carry_ref[...], head_ref[...])
        cp_w = pltpu.make_async_copy(head_ref, dst_ref.at[pl.ds(c_rf_al, ar)], rmw_sem)
        cp_w.start()
        cp_w.wait()

    def copy_out(self, dst_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_sends is not None and self.window_ref is not None
        slot = self.current_copy_out_slot
        sem = self.sem_sends.at[slot]
        p_id = grid_indices[0]
        ar = self.row_align
        tile_rows = self.window_ref.shape[1]
        carry_ref = self.carry_ref.ref
        head_ref = self.head_ref.ref
        carry_smem = self.carry_smem.ref
        rmw_sem = self.rmw_sem.ref
        aligned_out_ref = self.aligned_out_ref.ref
        work_ref = aligned_out_ref.at[slot]
        w_rows = aligned_out_ref.shape[1]
        v_dim = self.window_ref.shape[-1]
        iota_ar = jax.lax.broadcasted_iota(jnp.int32, (ar, v_dim), 0)

        dr = self.metadata_ref.p_id_to_r_base[p_id, 0]
        ds = self.metadata_ref.p_id_to_r_size[p_id, 0]
        rf = (dr // ar) * ar
        rem = dr - rf
        end_pos = dr + ds
        ef = (end_pos // ar) * ar
        e_rem = end_pos - ef
        wr = ef - rf

        c_rf = carry_smem[0]
        c_val = carry_smem[1]
        is_contig = jnp.logical_and(c_val > 0, dr == c_rf + c_val)

        @pl.when(jnp.logical_and(c_val > 0, jnp.logical_not(is_contig)))
        def _flush_prev():
            self._rmw_flush(dst_ref, c_rf, c_val)

        work_ref.at[pl.ds(0, tile_rows)][...] = self.window_ref[slot]

        @pl.when(rem != 0)
        def _shift_down():
            @pl.when((rem & 8) != 0)
            def _d8():
                work_ref[...] = pltpu.roll(work_ref[...], 8, axis=0)

            @pl.when((rem & 4) != 0)
            def _d4():
                work_ref[...] = pltpu.roll(work_ref[...], 4, axis=0)

            @pl.when((rem & 2) != 0)
            def _d2():
                work_ref[...] = pltpu.roll(work_ref[...], 2, axis=0)

            @pl.when((rem & 1) != 0)
            def _d1():
                work_ref[...] = pltpu.roll(work_ref[...], 1, axis=0)

            @pl.when(is_contig)
            def _from_carry():
                work_ref.at[pl.ds(0, ar)][...] = jnp.where(
                    iota_ar < rem, carry_ref[...], work_ref[0:ar]
                )

            @pl.when(jnp.logical_not(is_contig))
            def _from_hbm():
                cp = pltpu.make_async_copy(dst_ref.at[pl.ds(rf, ar)], head_ref, rmw_sem)
                cp.start()
                cp.wait()
                work_ref.at[pl.ds(0, ar)][...] = jnp.where(
                    iota_ar < rem, head_ref[...], work_ref[0:ar]
                )

        @pl.when(e_rem > 0)
        def _save_tail():
            for blk in range(w_rows // ar):
                r0 = blk * ar

                @pl.when(wr == r0)
                def _copy_blk(r0=r0):
                    carry_ref[...] = work_ref[r0 : r0 + ar]

        @pl.when(wr > 0)
        def _send():
            pltpu.make_async_copy(
                aligned_out_ref.at[slot, pl.ds(0, wr)],
                dst_ref.at[pl.ds(rf, wr)],
                sem,
            ).start()

        carry_smem[0] = ef
        carry_smem[1] = e_rem

    def wait_out(self, dst_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_sends is not None and self.window_ref is not None
        slot = self.current_wait_out_slot
        sem = self.sem_sends.at[slot]
        p_id = grid_indices[0]
        ar = self.row_align
        dr = self.metadata_ref.p_id_to_r_base[p_id, 0]
        ds = self.metadata_ref.p_id_to_r_size[p_id, 0]
        rf = (dr // ar) * ar
        ef = ((dr + ds) // ar) * ar
        wr = ef - rf

        @pl.when(wr > 0)
        def _w():
            w = self.aligned_out_ref.ref.at[slot, pl.ds(0, wr)]
            pltpu.make_async_copy(w, w, sem).wait()


def _outer_kernel_bf16_epi_unaligned(
    metadata_ref: memory_ref.MetadataRef,
    qkv_ref: jax.Array,
    b_ref: jax.Array,
    a_ref: jax.Array,
    states_ref: jax.Array | tuple[jax.Array, jax.Array],
    in_act_ref: jax.Array | None,
    weights_ref: memory_ref.WeightRefs,
    norm_weight_ref: jax.Array,
    out_ref: jax.Array,
    states_out_ref: jax.Array | tuple[jax.Array, jax.Array],
    carry_conv_scratch_ref: jax.Array,
    carry_recurrent_scratch_ref: jax.Array,
    *,
    cfg: config.GDNConfig,
    out_norm_eps: float,
    num_lanes: int,
    zero_tail_rows: bool,
):
    """Pallas outer kernel for unaligned 2D PER_SEQ super-tile with fused BF16 epi."""
    del in_act_ref
    if cfg.is_shared:
        assert not isinstance(states_ref, tuple)
        assert not isinstance(states_out_ref, tuple)
        conv_state_ref = recurrent_state_ref = states_ref
        conv_state_out_ref = recurrent_state_out_ref = states_out_ref
    else:
        assert len(states_ref) == 2
        assert len(states_out_ref) == 2
        conv_state_ref, recurrent_state_ref = states_ref
        conv_state_out_ref, recurrent_state_out_ref = states_out_ref

    tile_rows = cfg.chunk_size
    v_dim = cfg.v_dim_size
    in_cols = cfg.dim_size + v_dim
    row_align = 16
    in_rows = tile_rows + row_align
    bc = cfg.num_buffers

    pipeline_mode = pl.Buffered(buffer_count=bc, use_lookahead=False)
    bs_p = functools.partial(
        pl.BlockSpec,
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i,),
        pipeline_mode=pipeline_mode,
    )
    conv_shape = (cfg.prev_kernel_size, 1, cfg.dim_size)
    packing = 4 // jnp.dtype(cfg.dtypes.recurrent_state).itemsize
    recurrent_shape = (
        cfg.num_v_heads,
        cfg.kq_head_dim // packing,
        cfg.v_head_dim,
    )
    state_in_p = functools.partial(
        memory_ref.StateInBufferedRef.input,
        buffer_count=bc,
        use_lookahead=False,
        cfg=cfg,
        metadata_ref=metadata_ref,
    )
    state_out_p = functools.partial(
        memory_ref.StateOutBufferedRef.output,
        buffer_count=bc,
        use_lookahead=False,
        cfg=cfg,
        metadata_ref=metadata_ref,
    )
    conv_in_alloc = state_in_p(
        spec=bs_p(block_shape=(1, 1, *conv_shape)),
        dtype_or_type=cfg.dtypes.conv_state,
        offset=cfg.conv_hbm_offset,
    )
    recurrent_in_alloc = state_in_p(
        spec=bs_p(block_shape=(1, 1, *recurrent_shape)),
        dtype_or_type=jnp.uint32,
        offset=cfg.recurrent_hbm_offset,
    )
    conv_out_alloc = state_out_p(
        spec=bs_p(block_shape=(1, 1, *conv_shape)),
        dtype_or_type=cfg.dtypes.conv_state,
        offset=cfg.conv_hbm_offset,
    )
    recurrent_out_alloc = state_out_p(
        spec=bs_p(block_shape=(1, 1, *recurrent_shape)),
        dtype_or_type=jnp.uint32,
        offset=cfg.recurrent_hbm_offset,
    )

    pad_v = cfg.aligned_num_v_heads - cfg.num_v_heads
    a_log_p = jnp.pad(weights_ref.gdn.a_log[...], ((0, pad_v))).reshape(
        1, 1, cfg.aligned_num_v_heads
    )
    neg_exp_a_log = -jnp.exp(a_log_p.astype(jnp.float32))
    dt_bias_v = (
        jnp.pad(weights_ref.gdn.dt_bias[...], ((0, pad_v)))
        .reshape(1, 1, cfg.aligned_num_v_heads)
        .astype(jnp.float32)
    )

    def _body(qkv_s, b_s, a_s, ci_s, ri_s, y_s, co_s, ro_s, *scratches):
        return _run_2d_per_seq_super_tile_epi(
            qkv_s,
            b_s,
            a_s,
            ci_s,
            ri_s,
            (y_s,),
            co_s,
            ro_s,
            *scratches,
            cfg=cfg,
            neg_exp_a_log=neg_exp_a_log,
            dt_bias_v=dt_bias_v,
            out_norm_eps=out_norm_eps,
            num_lanes=num_lanes,
            emit_fp8_epilogue=False,
        )

    num_tiles = metadata_ref.num_tiles[...]
    scratches = (
        metadata_ref,
        weights_ref,
        norm_weight_ref,
        carry_conv_scratch_ref,
        carry_recurrent_scratch_ref,
    )
    qkv_spec = bs_p(block_shape=(tile_rows, in_cols))
    b_spec = bs_p(block_shape=(tile_rows, cfg.aligned_num_v_heads))
    a_spec = bs_p(block_shape=(tile_rows, cfg.aligned_gate_dim))
    out_spec = bs_p(block_shape=(tile_rows, v_dim))

    @pl.with_scoped(
        raw_qkv=pltpu.VMEM((bc, in_rows, in_cols), jnp.bfloat16),
        raw_b=pltpu.VMEM((bc, in_rows, cfg.aligned_num_v_heads), jnp.bfloat16),
        raw_a=pltpu.VMEM((bc, in_rows, cfg.aligned_gate_dim), jnp.bfloat16),
        aligned_out=pltpu.VMEM((bc, in_rows, v_dim), jnp.bfloat16),
        carry_y=pltpu.VMEM((row_align, v_dim), jnp.bfloat16),
        head_y=pltpu.VMEM((row_align, v_dim), jnp.bfloat16),
        carry_smem=pltpu.SMEM((2,), jnp.int32),
        rmw_sem=pltpu.SemaphoreType.DMA,
    )
    def _run_scoped(
        raw_qkv, raw_b, raw_a, aligned_out, carry_y, head_y, carry_smem, rmw_sem
    ):
        carry_smem[0] = jnp.int32(-1)
        carry_smem[1] = jnp.int32(0)
        qkv_alloc = _UnalignedIn2DBufferedRef.create(
            spec=qkv_spec,
            dtype_or_type=qkv_ref,
            buffer_type=pltpu.BufferType.INPUT,
            buffer_count=bc,
            use_lookahead=False,
            cfg=cfg,
            metadata_ref=metadata_ref,
            raw_ref=_UnalignedRefBox(raw_qkv),
            row_align=row_align,
        )
        b_alloc = _UnalignedIn2DBufferedRef.create(
            spec=b_spec,
            dtype_or_type=b_ref,
            buffer_type=pltpu.BufferType.INPUT,
            buffer_count=bc,
            use_lookahead=False,
            cfg=cfg,
            metadata_ref=metadata_ref,
            raw_ref=_UnalignedRefBox(raw_b),
            row_align=row_align,
        )
        a_alloc = _UnalignedIn2DBufferedRef.create(
            spec=a_spec,
            dtype_or_type=a_ref,
            buffer_type=pltpu.BufferType.INPUT,
            buffer_count=bc,
            use_lookahead=False,
            cfg=cfg,
            metadata_ref=metadata_ref,
            raw_ref=_UnalignedRefBox(raw_a),
            row_align=row_align,
        )
        out_alloc = _UnalignedOut2DBufferedRef.create(
            spec=out_spec,
            dtype_or_type=jnp.bfloat16,
            buffer_type=pltpu.BufferType.OUTPUT,
            buffer_count=bc,
            use_lookahead=False,
            cfg=cfg,
            metadata_ref=metadata_ref,
            aligned_out_ref=_UnalignedRefBox(aligned_out),
            carry_ref=_UnalignedRefBox(carry_y),
            head_ref=_UnalignedRefBox(head_y),
            carry_smem=_UnalignedRefBox(carry_smem),
            rmw_sem=_UnalignedRefBox(rmw_sem),
            row_align=row_align,
        )
        pipe = pltpu.emit_pipeline(
            body=_body,
            grid=(num_tiles,),
            in_specs=(
                qkv_spec,
                b_spec,
                a_spec,
                conv_in_alloc.spec,
                recurrent_in_alloc.spec,
            ),
            out_specs=(out_spec, conv_out_alloc.spec, recurrent_out_alloc.spec),
        )

        @pl.with_scoped(
            allocations=(
                qkv_alloc,
                b_alloc,
                a_alloc,
                conv_in_alloc,
                recurrent_in_alloc,
                out_alloc,
                conv_out_alloc,
                recurrent_out_alloc,
            ),
        )
        def _exec(allocations):
            pipe(
                qkv_ref,
                b_ref,
                a_ref,
                conv_state_ref,
                recurrent_state_ref,
                out_ref,
                conv_state_out_ref,
                recurrent_state_out_ref,
                scratches=scratches,
                allocations=allocations,
            )

        _exec()

        c_rf = carry_smem[0]
        c_val = carry_smem[1]

        @pl.when(c_val > 0)
        def _flush_final():
            out_alloc._rmw_flush(out_ref, c_rf, c_val)

        if zero_tail_rows:
            last_p = jnp.maximum(num_tiles - 1, 0)
            end_r = (
                metadata_ref.p_id_to_r_base[last_p, 0]
                + metadata_ref.p_id_to_r_size[last_p, 0]
            )
            valid_rows = jnp.where(num_tiles > 0, end_r, jnp.int32(0))
            valid_chunks = (valid_rows + row_align - 1) // row_align
            total_chunks = cfg.batch_size // row_align
            rem_tail = valid_rows & (row_align - 1)

            @pl.when(jnp.logical_and(num_tiles > 0, rem_tail > 0))
            def _z_partial_tail():
                iota_ar = jax.lax.broadcasted_iota(jnp.int32, (row_align, v_dim), 0)
                rf_t = (valid_rows // row_align) * row_align
                cp = pltpu.make_async_copy(
                    out_ref.at[pl.ds(rf_t, row_align)], head_y, rmw_sem
                )
                cp.start()
                cp.wait()
                head_y[...] = jnp.where(
                    iota_ar < rem_tail, head_y[...], jnp.bfloat16(0.0)
                )
                cp2 = pltpu.make_async_copy(
                    head_y, out_ref.at[pl.ds(rf_t, row_align)], rmw_sem
                )
                cp2.start()
                cp2.wait()

            @pl.when(valid_chunks < total_chunks)
            def _zero_rest():
                head_y[...] = jnp.zeros(head_y.shape, dtype=jnp.bfloat16)

                def _cond(ci):
                    return ci < total_chunks

                def _zb(ci):
                    pos = ci * row_align
                    cp = pltpu.make_async_copy(
                        head_y, out_ref.at[pl.ds(pos, row_align)], rmw_sem
                    )
                    cp.start()
                    cp.wait()
                    return ci + 1

                jax.lax.while_loop(_cond, _zb, valid_chunks)

    _run_scoped()


def _call_bf16_epi_unaligned(
    cfg: config.GDNConfig,
    meta_2d: memory_ref.MetadataRef,
    in_states: jax.Array | tuple[jax.Array, jax.Array],
    qkv_in: jax.Array,
    b_in: jax.Array,
    a_in: jax.Array,
    weights: memory_ref.WeightRefs,
    norm_w: jax.Array,
    in_act: jax.Array | None,
    *,
    out_norm_eps: float,
    num_lanes: int,
    zero_initialize_out: bool,
) -> tuple[jax.Array, jax.Array | tuple[jax.Array, jax.Array]]:
    """Invoke zero-pack unaligned 2D super-tile with fused BF16 RMSNormGated epi."""
    smem_s = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem_s = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm_s = pl.BlockSpec(memory_space=pltpu.HBM)
    metadata_spec = jax.tree.map(lambda _: smem_s, meta_2d)
    state_spec = jax.tree.map(lambda _: hbm_s, in_states)
    weights_spec = jax.tree.map(lambda _: vmem_s, weights)
    scratch_all = cfg.get_scratch_shape_dict()
    scratch_shapes = {
        "carry_conv_scratch_ref": scratch_all["carry_conv_scratch_ref"],
        "carry_recurrent_scratch_ref": scratch_all["carry_recurrent_scratch_ref"],
    }
    state_pos = len(meta_2d) + 3
    num_states = len(jax.tree.leaves(in_states))
    input_output_aliases: dict[int, int] = {
        state_pos + i: 1 + i for i in range(num_states)
    }
    in_act_spec = hbm_s if in_act is not None else None
    if in_act is not None:
        input_output_aliases[state_pos + num_states] = 0
    y_struct = jax.ShapeDtypeStruct((cfg.batch_size, cfg.v_dim_size), jnp.bfloat16)
    vmem_limit = int(0.90 * pltpu.get_tpu_info().vmem_capacity_bytes)
    y_out, states_out = pl.pallas_call(
        functools.partial(
            _outer_kernel_bf16_epi_unaligned,
            cfg=cfg,
            out_norm_eps=out_norm_eps,
            num_lanes=num_lanes,
            zero_tail_rows=zero_initialize_out if in_act is None else False,
        ),
        out_shape=(y_struct, in_states),
        in_specs=(
            metadata_spec,
            hbm_s,
            hbm_s,
            hbm_s,
            state_spec,
            in_act_spec,
            weights_spec,
            vmem_s,
        ),
        out_specs=(hbm_s, state_spec),
        scratch_shapes=scratch_shapes,
        input_output_aliases=input_output_aliases,
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=vmem_limit,
        ),
        name=f"{cfg.get_kernel_name()}_bf16epi_unaligned",
        metadata=cfg.get_metadata(),
    )(meta_2d, qkv_in, b_in, a_in, in_states, in_act, weights, norm_w)
    return y_out, states_out


def _build_packed_2d_metadata(
    meta: memory_ref.MetadataRef,
    max_tokens: int,
    row_align: int = 16,
) -> tuple[memory_ref.MetadataRef, jax.Array]:
    """Derive 16-row-aligned input offsets while preserving original output rows."""
    r_sizes = meta.p_id_to_r_size.data.astype(jnp.int32)
    valid = jnp.arange(max_tokens, dtype=jnp.int32) < meta.num_tiles
    aligned_sizes = jnp.where(
        valid, ((r_sizes + row_align - 1) // row_align) * row_align, 0
    )
    cum = jnp.cumulative_sum(aligned_sizes, include_initial=True)
    packed_meta = dataclasses.replace(
        meta,
        p_id_to_r_base=memory_ref.SmemWrapper(cum[:-1], meta.p_id_to_r_base.shape),
        p_id_to_out_r_base=meta.p_id_to_r_base,
    )
    return packed_meta, cum[-1]


def _pf_starts_aligned(
    query_start_loc: jax.Array,
    distribution: jax.Array,
    seq_ids: jax.Array,
    align: int,
    prefill_ckpt_offsets: jax.Array | None,
) -> jax.Array:
    """Return whether all PER_SEQ `[d0, d_end)` starts & ckpt offsets align."""
    d0 = distribution[0]
    d_end = distribution[-1]
    is_pf = jnp.logical_and(seq_ids >= d0, seq_ids < d_end)
    ok = jnp.all(jnp.where(is_pf, (query_start_loc % align) == 0, True))
    if prefill_ckpt_offsets is not None:
        seq_ids_n = seq_ids[:-1]
        is_pf_n = jnp.logical_and(seq_ids_n >= d0, seq_ids_n < d_end)
        ok = jnp.logical_and(
            ok,
            jnp.all(
                jnp.where(
                    jnp.logical_and(is_pf_n, prefill_ckpt_offsets >= 0),
                    (prefill_ckpt_offsets % align) == 0,
                    True,
                )
            ),
        )
    return ok


FUSED_CONV1D_GDN_STATIC_ARGNAMES: tuple[str, ...] = (
    "n_kq",
    "n_v",
    "d_k",
    "d_v",
    "kernel_size",
    "num_spec_tokens",
    "decode_tile_size",
    "mixed_tile_size",
    "batched_only",
    "prefill_only",
    "zero_initialize_out",
    "compute_precision",
    "recurrent_dtype",
    "conv_dtype",
    "attention_mode",
    "gate_lower_bound",
    "beta_scale",
    "kernel_act_dtype",
    "kernel_conv_weight_dtype",
    "out_norm_eps",
    "fallback_epilogue_fn",
    "emit_fp8_epilogue",
)


@jax.jit(
    donate_argnames=("states",),
    static_argnames=FUSED_CONV1D_GDN_STATIC_ARGNAMES,
)
def fused_conv1d_gdn(
    qkv: jax.Array,  # [batch_size, n_kq * d_k * 2 + n_v * d_v = dim_size]
    b: jax.Array,  # [batch_size, n_v]
    a: jax.Array,  # [batch_size, n_v]; [batch_size, n_v * d_k] for KDA
    states: jax.Array | tuple[jax.Array, jax.Array],
    conv_weight: jax.Array,  # [kernel_size - 1, dim_size]
    conv_bias: jax.Array | None,  # [dim_size]
    a_log: jax.Array,  # [n_v]
    dt_bias: jax.Array,  # [n_v] for GDN, [n_v, d_k] for KDA
    query_start_loc: jax.Array,  # [num_seqs + 1]
    state_indices: jax.Array,  # [num_seqs]
    distribution: jax.Array,  # [3]
    seq_lens: jax.Array,  # [num_seqs]
    read_offsets: jax.Array | None = None,  # [num_seqs]
    ckpt_indices: jax.Array | None = None,  # [num_seqs, num_spec_tokens + 1]
    prefill_ckpt_offsets: jax.Array | None = None,  # [num_seqs]
    prefill_ckpt_indices: jax.Array | None = None,  # [num_seqs]
    replay_meta: jax.Array | None = None,  # [num_seqs] int32 in {0, 1, 2}
    must_materialize: jax.Array | None = None,  # [num_seqs] int32 in {0, 1}
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    attention_mode: config.AttentionMode = config.AttentionMode.GDN,
    gate_lower_bound: float | None = None,
    beta_scale: float = 1.0,
    recurrent_dtype: jnp.dtype | None = None,
    conv_dtype: jnp.dtype | None = None,
    num_spec_tokens: int = 0,
    batched_only: bool = False,
    prefill_only: bool = False,
    zero_initialize_out: bool = True,
    compute_precision: jnp.dtype = jnp.float32.dtype,
    kernel_act_dtype: jnp.dtype = jnp.float32.dtype,
    kernel_conv_weight_dtype: jnp.dtype = jnp.float32.dtype,
    # TODO(kyuyeunk): Calculate tile size based on input dimensions.
    decode_tile_size: int = 4,
    mixed_tile_size: int = 64,
    out_norm_weight: jax.Array | None = None,
    out_norm_eps: float = 1e-6,
    fallback_epilogue_fn: (
        Callable[[jax.Array, jax.Array, jax.Array], Any] | None
    ) = None,
    emit_fp8_epilogue: bool = True,
) -> tuple[
    jax.Array | tuple[jax.Array, jax.Array],
    jax.Array | tuple[jax.Array, jax.Array],
]:
    """Perform conv1d and gdn in a single fused kernel.

    Args:
        qkv: Mixed query, key, value input tensor of shape [batch_size, dim_size],
            where `dim_size = n_kq * d_k * 2 + n_v * d_v`.
        b: b tensor (for beta) of shape [batch_size, n_v].
        a: a tensor (for g) of shape [batch_size, n_v].
        conv_state: Convolution state cache tensor of shape [num_seqs + 1,
            kernel_size - 1, dim_size] containing the last (kernel_size - 1) tokens
            from the last sequence invocation. The first slot is a null block used for
            padded or invalid tokens. It may contain garbage data if it is a first
            invocation of a sequence. None when `state_source` carries the states.
        recurrent_state: Recurrent state cache tensor of shape [num_seqs + 1, n_v,
            d_k, d_v]. The first slot is a null block used for padded or invalid
            tokens. It may contain garbage data if it is a first invocation of a
            sequence. None when `state_source` carries the states.
        conv_weight: Convolution weight tensor of shape [kernel_size - 1, dim_size].
        conv_bias: Optional convolution bias tensor of shape [dim_size].
        a_log: a_log tensor of shape [n_v].
        dt_bias: dt_bias tensor of shape [n_v]; [n_v, d_k] under KDA, whose
            gate is per-channel. Kept 2D rather than flattened because the
            KDA path reshapes it to broadcast over (head, channel), and
            Mosaic rejects that shape cast from a flat vector
            ("infer-vector-layout: unsupported shape cast").
        query_start_loc: Start locations of sequences of shape [num_seqs + 1].
        state_indices: Indices mapping sequences to state cache slots of shape
            [num_seqs]. With speculative decoding these are the *base* slots
            of per-request groups of `num_spec_tokens + 1` consecutive slots.
        distribution: Tensor of shape [3] int32 — [decode_end, prefill_end,
            mixed_end]. With `num_spec_tokens > 0`, the first segment holds
            speculative verify windows of up to `num_spec_tokens + 1` tokens
            rather than 1-token decodes.
        seq_lens: Sequence lengths for each sequence of shape [num_seqs].
        read_offsets: Optional [num_seqs] int32 — per-sequence state read
            offset (num_accepted - 1 from the last verify step). Windowed
            sequences read their initial state from
            `state_indices[s] + read_offsets[s]` and write one checkpoint
            per window position to `state_indices[s] + t`. Required when
            `num_spec_tokens > 0`.
        prefill_ckpt_offsets: Optional [num_seqs] int32. Query token offset
            of each sequence's internal prefill checkpoint (0 for none). When
            0 < offset < query_len and prefill_ckpt_indices is non-negative,
            the state after the first offset query tokens is also written,
            encoded like the final state, to block prefill_ckpt_indices[s].
            Must be passed together with prefill_ckpt_indices.
        prefill_ckpt_indices: Optional [num_seqs] int32. Destination state
            block of each sequence's prefill checkpoint (-1 for none).
        n_kq: Number of key/query heads.
        n_v: Number of value heads.
        d_k: Key/query dimension.
        d_v: Value dimension.
        kernel_size: Convolution kernel size.
        attention_mode: `GDN` for the per-head scalar gate, `KDA` for the
            per-channel one. Selects which compute path runs.
        gate_lower_bound: KDA only, and must be negative. `None` gives the
            unbounded gate `-exp(A_log) * softplus(g + dt_bias)`
            (Kimi-Linear-48B); a float gives the bounded
            `gate_lower_bound * sigmoid(exp(A_log) * (g + dt_bias))` (every K3
            variant, at -5.0). Different functions of the same weights, so a
            mismatch with the model's KDA config silently changes the decay.
        beta_scale: KDA only. Scales the delta-rule step size,
            `beta = beta_scale * sigmoid(b)`. 1.0 (Kimi) keeps beta in
            [0, 1]; OLMo 3.5 uses 2.0 (allow_neg_eigval).
        num_spec_tokens: Number of speculative draft tokens (0 gives the
            plain 1-token-per-sequence decode path).
        batched_only: Run only the leading decode/verify segment.
        prefill_only: Run only PER_SEQ, leaving decode/verify checkpoints
            untouched. Mutually exclusive with batched_only.
        zero_initialize_out: Whether to zero-initialize the output buffer before
            executing non-batched sequences.
        compute_precision: Computation precision dtype.
        kernel_act_dtype: Dtype qkv, b and a are cast to before the kernel.
        kernel_conv_weight_dtype: Dtype conv_weight and conv_bias are cast to
            before the kernel.
        decode_tile_size: Tile size along sequence dimension for decode sequences.
            Ignored when TPU_ENABLE_GDN_DYNAMIC_TILING is set.
        mixed_tile_size: Tile size along token/chunk dimension for prefill/mixed
            sequences. Ignored when TPU_ENABLE_GDN_DYNAMIC_TILING is set.

    Returns:
        new_states: The updated state cache, aliased in place, with the same
            structure as `states`.
        out: Fused output tensor.
    """
    # TODO(kyuyeunk): Support bf16
    if jnp.dtype(kernel_act_dtype) != jnp.float32:
        raise ValueError(
            f"kernel_act_dtype must be float32; got {jnp.dtype(kernel_act_dtype).name}."
        )

    act_out_dtype = qkv.dtype

    is_shared = isinstance(states, jax.Array)
    if is_shared:
        state_packing = 4 // states.dtype.itemsize
        # Ensure compact layout is used.
        assert states.shape[-2] == state_packing
        assert conv_dtype is not None
        assert recurrent_dtype is not None
    else:
        assert len(states) == 2
        recurrent_dtype = states[1].dtype
        conv_dtype = states[0].dtype
    # Conv1D reads the compact layout, which needs fp32. The recurrent state
    # may be bf16: it is upcast once on load and rounded once on store.
    if jnp.dtype(conv_dtype) != jnp.float32 or jnp.dtype(recurrent_dtype) not in (
        jnp.dtype(jnp.float32),
        jnp.dtype(jnp.bfloat16),
    ):
        raise NotImplementedError(
            "GDN v3 needs an fp32 conv state and an fp32 or bf16 recurrent "
            f"state; got conv={conv_dtype} recurrent={recurrent_dtype}."
        )

    qkv_raw, b_raw, a_raw = qkv, b, a
    raw_act_dtype = jnp.dtype(qkv_raw.dtype)

    # Step 1: Validate inputs.
    is_kda = attention_mode == config.AttentionMode.KDA
    if gate_lower_bound is not None:
        if not is_kda:
            raise ValueError(
                "gate_lower_bound only applies to KDA; got "
                f"attention_mode={attention_mode}."
            )
        # The chunked solve needs every causal exponent g_r - g_t to stay
        # non-positive, which `gate_lower_bound * sigmoid(.)` only satisfies
        # for a negative bound.
        if gate_lower_bound >= 0:
            raise ValueError(
                "gate_lower_bound must be negative (it bounds a log-decay); "
                f"got {gate_lower_bound}. A non-negative bound makes the gate "
                "increase along the chunk, which this kernel does not "
                "support."
            )

    if beta_scale != 1.0 and not is_kda:
        # GDN's delta rule has the same beta; only the KDA path scales it.
        raise NotImplementedError(
            "beta_scale is only implemented for KDA; got "
            f"attention_mode={attention_mode}."
        )
    if beta_scale <= 0:
        raise ValueError(f"beta_scale must be positive; got {beta_scale}.")

    num_seqs = state_indices.size
    batch_size, qkv_cols = qkv_raw.shape
    dim = conv_weight.shape[0]
    assert qkv_cols >= dim, f"Expected qkv width >= {dim}, got {qkv_cols}."
    assert conv_weight.shape == (dim, 1, kernel_size)
    if conv_bias is not None:
        assert conv_bias.shape == (dim,)
    assert query_start_loc.shape == (num_seqs + 1,)
    assert state_indices.shape == (num_seqs,)
    assert distribution.shape == (3,)
    if num_spec_tokens > 0:
        assert read_offsets is not None, (
            "read_offsets is required when num_spec_tokens > 0"
        )
    if read_offsets is None:
        read_offsets = jnp.zeros_like(state_indices)
    assert read_offsets.shape == (num_seqs,)
    if ckpt_indices is not None:
        # One source block per checkpoint (vLLM's ssm_state_indices scheme):
        # checkpoint t of sequence s lives at block ckpt_indices[s, t], so
        # the pool block only ever has to hold a single state.
        assert ckpt_indices.shape == (num_seqs, num_spec_tokens + 1)
    else:
        # Iniitalize the ckpt_indices to default value.
        spec_offset = jnp.arange(num_spec_tokens + 1).reshape(1, -1)
        ckpt_indices = state_indices.reshape(-1, 1) + spec_offset
    assert (prefill_ckpt_offsets is None) == (prefill_ckpt_indices is None), (
        "prefill_ckpt_offsets and prefill_ckpt_indices go together"
    )
    if prefill_ckpt_offsets is not None:
        assert prefill_ckpt_indices is not None
        assert prefill_ckpt_offsets.shape == (num_seqs,), prefill_ckpt_offsets.shape
        assert prefill_ckpt_indices.shape == (num_seqs,), prefill_ckpt_indices.shape
        prefill_ckpt_offsets = prefill_ckpt_offsets.astype(jnp.int32)
        prefill_ckpt_indices = prefill_ckpt_indices.astype(jnp.int32)

    assert (replay_meta is None) == (must_materialize is None), (
        "replay_meta and must_materialize go together"
    )
    if replay_meta is not None:
        assert must_materialize is not None
        assert replay_meta.shape == (num_seqs,), replay_meta.shape
        assert must_materialize.shape == (num_seqs,), must_materialize.shape
        replay_meta = replay_meta.astype(jnp.int32)
        must_materialize = must_materialize.astype(jnp.int32)

    act_in_dtype = jnp.dtype(kernel_act_dtype)

    tpu_info = pltpu.get_tpu_info()
    num_lanes = tpu_info.num_lanes
    num_sublanes = tpu_info.num_sublanes
    # The unified pool addresses its state regions in lane-row granules
    # (`_GranuleStateRef._granule_width`), which a wider value head would
    # straddle.
    if is_shared and d_v != num_lanes:
        raise NotImplementedError(
            f"The unified KV pool requires d_v == {num_lanes}; got d_v={d_v}."
        )
    # A bf16 recurrent state is packed (d_k // 2, 2, d_v) before the uint32
    # bitcast; the full-row granule for d_v > num_lanes is only exercised for
    # fp32 states.
    if not is_shared and jnp.dtype(recurrent_dtype) == jnp.bfloat16 and d_v > num_lanes:
        raise NotImplementedError(
            f"A bf16 recurrent state requires d_v <= {num_lanes}; got d_v={d_v}."
        )
    packing = 4 // act_in_dtype.itemsize
    padded_batch_size = pl.cdiv(batch_size, packing) * packing
    decode_tile_size = min(decode_tile_size, batch_size, num_seqs)
    aligned_num_v_heads = pl.cdiv(n_v, num_lanes) * num_lanes
    window_size = num_spec_tokens + 1
    decode_vmem_limit_bytes = config.GDNConfig.get_vmem_limit_bytes(window_size)

    if envs.TPU_ENABLE_GDN_DYNAMIC_TILING:
        decode_tile_size, mixed_tile_size = tiling.get_tile_sizes(
            batch_size=batch_size,
            num_seqs=num_seqs,
            padded_batch_size=padded_batch_size,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            conv_state_dim_size=dim if is_shared else states[0].shape[-1],
            act_out_dtype=act_out_dtype,
            recurrent_state_dtype=recurrent_dtype,
            num_lanes=num_lanes,
            decode_vmem_limit_bytes=config.GDNConfig.get_tiling_vmem_limit_bytes(
                window_size
            ),
            mixed_vmem_limit_bytes=config.GDNConfig.get_tiling_vmem_limit_bytes(),
            window_size=window_size,
            attention_mode=attention_mode,
            num_sublanes=num_sublanes,
        )
        logger.info_once(
            "%s dynamic tiling: num_seqs=%d batch=%d window=%d -> T=%d C=%d",
            attention_mode.value.upper(),
            num_seqs,
            batch_size,
            window_size,
            decode_tile_size,
            mixed_tile_size,
        )
    else:
        if (
            attention_mode == config.AttentionMode.GDN
            and envs.TPU_GDN_PREFILL_CHUNK_SIZE is not None
        ):
            mixed_tile_size = envs.TPU_GDN_PREFILL_CHUNK_SIZE
            logger.info_once(
                "%s prefill chunk override: TPU_GDN_PREFILL_CHUNK_SIZE=%d",
                attention_mode.value.upper(),
                mixed_tile_size,
            )
        # Round the static clip down to a power of two so a small
        # non-power-of-two token bucket (e.g. TPU_TOKEN_BUCKET_EXTRA or tiny
        # max_num_batched_tokens) stays divisible by triangular_block_size.
        mixed_tile_size = tiling.clip_mixed_tile_size(mixed_tile_size, batch_size)
        # Each sequence holds 1 input state slot plus `window` output
        # checkpoint slots per buffer in VMEM, at every window size. Shrink
        # the tile so the double-buffered windows fit in roughly half the
        # scoped-VMEM budget.
        window = num_spec_tokens + 1
        num_buffers = config.GDNConfig.__dataclass_fields__["num_buffers"].default
        state_positions = 1 + window
        rec_itemsize = jnp.dtype(recurrent_dtype).itemsize
        if window > 1 and not is_kda:
            # Streaming keeps double-buffered inputs plus single-buffered
            # per-step checkpoint staging (`2 + window` slots total) instead of
            # double-buffering every checkpoint window.
            recurrent_bytes_total = (2 + window) * n_v * d_k * d_v * rec_itemsize
            other_bytes_per_buffer = state_positions * (
                kernel_size - 1
            ) * dim * 4 + window * (
                dim * 4 + 2 * aligned_num_v_heads * 4 + n_v * d_v * 2
            )
            bytes_per_seq = recurrent_bytes_total + num_buffers * other_bytes_per_buffer
            # Reserve ~28% of scoped VMEM for working state, weights, and spills.
            stream_budget = int(0.72 * decode_vmem_limit_bytes)
            fit = max(1, stream_budget // bytes_per_seq)
            pow2_fit = 1 << (fit.bit_length() - 1)
            decode_tile_size = max(1, min(decode_tile_size, pow2_fit))
        else:
            recurrent_bytes_per_seq = state_positions * n_v * d_k * d_v * rec_itemsize
            bytes_per_seq = (
                # Recurrent checkpoints — the dominant term.
                recurrent_bytes_per_seq
                # Conv checkpoints (fp32).
                + state_positions * (kernel_size - 1) * dim * 4
                # qkv (fp32), b/a (fp32), out (act_out).
                + window * (dim * 4 + 2 * aligned_num_v_heads * 4 + n_v * d_v * 2)
            )
            spec_tile_budget = (decode_vmem_limit_bytes // 2) // num_buffers
            decode_tile_size = max(
                1, min(decode_tile_size, spec_tile_budget // bytes_per_seq)
            )
        if num_spec_tokens > 0 and is_kda:
            # Static fallback keeps one sequence per KDA verify tile when
            # TPU_ENABLE_GDN_DYNAMIC_TILING is off.
            decode_tile_size = 1

    batch_padding_size = padded_batch_size - batch_size
    num_v_padding_size = aligned_num_v_heads - n_v
    # KDA's gate carries d_k channels per value head, so it pads out to a
    # lane multiple of n_v * d_k rather than of n_v.
    gate_dim = n_v * d_k if is_kda else n_v
    gate_padding_size = (pl.cdiv(gate_dim, num_lanes) * num_lanes) - gate_dim

    def _prepare_3d_act(
        q_: jax.Array, b_: jax.Array, a_: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        q_ = q_.astype(kernel_act_dtype)
        b_ = b_.astype(kernel_act_dtype)
        a_ = a_.astype(kernel_act_dtype)
        q_ = jnp.pad(q_, ((0, batch_padding_size), (0, 0)))
        b_ = jnp.pad(b_, ((0, batch_padding_size), (0, num_v_padding_size)))
        a_ = jnp.pad(a_, ((0, batch_padding_size), (0, gate_padding_size)))
        return (
            q_.reshape(padded_batch_size, 1, -1),
            b_.reshape(padded_batch_size, 1, -1),
            a_.reshape(padded_batch_size, 1, -1),
        )

    # TODO(kyuyeunk): Ensure no reshape is needed and convert to assertion.
    states_raw = states
    conv_state_shape = None
    recurrent_state_shape = None
    if not is_shared:
        conv_state_shape = states[0].shape
        rec_state = states[1]
        if jnp.dtype(recurrent_dtype) == jnp.bfloat16:
            recurrent_state_shape = rec_state.shape
            rec_state = rec_state.reshape(-1, n_v * (d_k // 2), 2, d_v)
        states = (states[0].reshape(-1, kernel_size - 1, 1, dim), rec_state)

    conv_weight_raw, conv_bias_raw = conv_weight, conv_bias
    # Step 3: Weights pre-processing.
    # TODO(kyuyeunk): To eliminate runtime cost, move this logic into model
    # loading stage.
    conv_weight = conv_weight.swapaxes(0, 2).astype(kernel_conv_weight_dtype)
    if conv_bias is not None:
        conv_bias = conv_bias.astype(kernel_conv_weight_dtype)

    # Step 4: Wrap inputs for the kernel.
    conv_weights = memory_ref.ConvWeightsRef(weight=conv_weight, bias=conv_bias)
    gdn_weights = memory_ref.GDNWeightsRef(a_log=a_log, dt_bias=dt_bias)
    weights = memory_ref.WeightRefs(conv=conv_weights, gdn=gdn_weights)

    # Step 5: Create specs.
    smem_spec = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    weights_spec = jax.tree.map(lambda _: vmem_spec, weights)

    # Exclude AttentionMode.KDA (beta in [0, 2) reaches 1.8e-1 BF16 error near
    # L=1.97 vs stock 1.8e-2); Schur doubling is validated for GDN beta in (0, 1).
    if attention_mode == config.AttentionMode.KDA and envs.TPU_GDN_SCHUR_TRI_INV:
        logger.warning_once(
            "Ignoring TPU_GDN_SCHUR_TRI_INV=1 for AttentionMode.KDA "
            "(beta in [0, 2) requires re-validation); using block forward-sub."
        )
    use_schur_tri_inv = (
        attention_mode == config.AttentionMode.GDN and envs.TPU_GDN_SCHUR_TRI_INV
    )
    if use_schur_tri_inv:
        logger.info_once(
            "GDN PER_SEQ triangular inversion: masked recursive Schur doubling "
            "(TPU_GDN_SCHUR_TRI_INV=1, mixed_tile_size=%d)",
            mixed_tile_size,
        )

    def _make_cfg(
        mode: config.GDNMode,
        *,
        use_2d_act: bool = False,
        tile_size_override: int | None = None,
        sub_chunk_size: int = 0,
    ) -> config.GDNConfig:
        if mode == config.GDNMode.PER_SEQ:
            tile_size = (
                mixed_tile_size if tile_size_override is None else tile_size_override
            )
            # Prefill / mixed sequences keep a single state checkpoint.
            window_size = 1
        else:
            tile_size = decode_tile_size
            window_size = num_spec_tokens + 1

        return config.GDNConfig(
            mode=mode,
            batch_size=padded_batch_size,
            kernel_size=kernel_size,
            tile_size=tile_size,
            sub_chunk_size=sub_chunk_size,
            fast_prefill_math=(
                use_schur_tri_inv
                and envs.TPU_GDN_FAST_PREFILL_MATH
                and mode == config.GDNMode.PER_SEQ
                and sub_chunk_size > 0
            ),
            window_size=window_size,
            dim_size=dim,
            num_kq_heads=n_kq,
            num_v_heads=n_v,
            kq_head_dim=d_k,
            v_head_dim=d_v,
            attention_mode=attention_mode,
            gate_lower_bound=gate_lower_bound,
            beta_scale=beta_scale,
            dtypes=config.Dtypes(
                act_in=raw_act_dtype if use_2d_act else act_in_dtype,
                act_out=act_out_dtype,
                compute=compute_precision,
                recurrent_state=recurrent_dtype,
                conv_state=conv_dtype,
            ),
            is_shared=is_shared,
            use_2d_act=use_2d_act,
            use_schur_tri_inv=(use_schur_tri_inv and mode == config.GDNMode.PER_SEQ),
        )

    def call_kernel(
        in_states: jax.Array | tuple[jax.Array, jax.Array],
        in_act: jax.Array | None,
        mode: config.GDNMode,
        qkv_in: jax.Array,
        b_in: jax.Array,
        a_in: jax.Array,
        *,
        use_2d_act: bool = False,
        tile_size_override: int | None = None,
        sub_chunk_size: int = 0,
        precomputed_metadata: memory_ref.MetadataRef | None = None,
    ) -> tuple[jax.Array, jax.Array | tuple[jax.Array, jax.Array]]:
        cfg = _make_cfg(
            mode,
            use_2d_act=use_2d_act,
            tile_size_override=tile_size_override,
            sub_chunk_size=sub_chunk_size,
        )
        window_size = cfg.window_size

        # Step 6: Metadata preprocessing. Will be executed multiple times per-layer
        # but will be CSEed by compiler when computed outside jax.lax.cond.
        if precomputed_metadata is not None:
            metadata_obj = precomputed_metadata
        elif mode != config.GDNMode.PER_SEQ:
            metadata_obj = metadata.compute_batched_seq_metadata(
                cfg=cfg,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                state_indices=state_indices,
                read_offsets=read_offsets,
                end_seq=distribution[0],
                ckpt_indices=ckpt_indices,
            )
        else:
            metadata_obj = metadata.compute_per_seq_metadata(
                cfg=cfg,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                state_indices=state_indices,
                read_offsets=read_offsets,
                start_seq=distribution[0],
                end_seq=distribution[-1],
                ckpt_indices=ckpt_indices,
                prefill_ckpt_offsets=prefill_ckpt_offsets,
                prefill_ckpt_indices=prefill_ckpt_indices,
            )

        metadata_spec = jax.tree.map(lambda _: smem_spec, metadata_obj)
        state_spec = jax.tree.map(lambda _: hbm_spec, in_states)
        scratch_shapes = cfg.get_scratch_shape_dict()
        if cfg.use_streaming_ckpt:
            scratch_shapes["pending_cnt_ref"] = pltpu.SMEM((window_size,), jnp.int32)
            scratch_shapes["sem_stream"] = pltpu.SemaphoreType.DMA((window_size,))
        else:
            scratch_shapes["pending_cnt_ref"] = None
            scratch_shapes["sem_stream"] = None

        # Step 7: Handle case where write needs to be done in existing out.
        input_output_aliases = {}
        state_pos = len(metadata_obj) + 3
        # This ensures the logic can support both unified and non-unified pool.
        num_states = len(jax.tree.leaves(in_states))
        for i in range(num_states):
            input_output_aliases[state_pos + i] = 1 + i
        act_pos = state_pos + num_states

        in_out_spec = None
        out_shape = cfg.get_out_shape()
        zero_tail_rows = use_2d_act and in_act is None and zero_initialize_out
        if in_act is None and zero_initialize_out and not zero_tail_rows:
            in_act = jnp.zeros_like(out_shape)
        if in_act is not None:
            out_shape = in_act
            in_out_spec = hbm_spec
            input_output_aliases[act_pos] = 0

        vmem_limit_bytes = config.GDNConfig.get_vmem_limit_bytes(window_size)

        return pl.pallas_call(
            functools.partial(outer_kernel, cfg=cfg, zero_tail_rows=zero_tail_rows),
            out_shape=(out_shape, in_states),
            in_specs=(
                metadata_spec,
                hbm_spec,
                hbm_spec,
                hbm_spec,
                state_spec,
                in_out_spec,
                weights_spec,
            ),
            out_specs=(hbm_spec, state_spec),
            scratch_shapes=scratch_shapes,
            input_output_aliases=input_output_aliases,
            compiler_params=pltpu.CompilerParams(
                disable_bounds_checks=True,
                vmem_limit_bytes=vmem_limit_bytes,
            ),
            name=cfg.get_kernel_name(),
            metadata=cfg.get_metadata(),
        )(
            metadata_obj,
            qkv_in,
            b_in,
            a_in,
            in_states,
            in_act,
            weights,
        )

    def call_kernel_epi(
        in_states: jax.Array | tuple[jax.Array, jax.Array],
        qkv_in: jax.Array,
        b_in: jax.Array,
        a_in: jax.Array,
        norm_w: jax.Array,
        *,
        tile_size_override: int,
        sub_chunk_size: int,
        precomputed_metadata: memory_ref.MetadataRef,
        emit_fp8: bool = True,
    ) -> tuple[
        jax.Array | tuple[jax.Array, jax.Array], jax.Array | tuple[jax.Array, jax.Array]
    ]:
        cfg = _make_cfg(
            config.GDNMode.PER_SEQ,
            use_2d_act=True,
            tile_size_override=tile_size_override,
            sub_chunk_size=sub_chunk_size,
        )
        metadata_spec = jax.tree.map(lambda _: smem_spec, precomputed_metadata)
        state_spec = jax.tree.map(lambda _: hbm_spec, in_states)
        scratch_all = cfg.get_scratch_shape_dict()
        scratch_shapes = {
            "carry_conv_scratch_ref": scratch_all["carry_conv_scratch_ref"],
            "carry_recurrent_scratch_ref": scratch_all["carry_recurrent_scratch_ref"],
        }
        out_prefix_count = 2 if emit_fp8 else 1
        input_output_aliases = {}
        state_pos = len(precomputed_metadata) + 3
        num_states = len(jax.tree.leaves(in_states))
        for i in range(num_states):
            input_output_aliases[state_pos + i] = out_prefix_count + i

        vmem_limit_bytes = config.GDNConfig.get_vmem_limit_bytes(1)
        if emit_fp8:
            xq_struct = jax.ShapeDtypeStruct(
                (padded_batch_size, n_v * d_v), jnp.float8_e4m3fn
            )
            sc_struct = jax.ShapeDtypeStruct(
                (padded_batch_size, num_lanes), jnp.float32
            )
            xq_out, sc_2d, states_out = pl.pallas_call(
                functools.partial(
                    outer_kernel_fp8_epi,
                    cfg=cfg,
                    out_norm_eps=out_norm_eps,
                    num_lanes=num_lanes,
                    zero_tail_rows=zero_initialize_out,
                ),
                out_shape=(xq_struct, sc_struct, in_states),
                in_specs=(
                    metadata_spec,
                    hbm_spec,
                    hbm_spec,
                    hbm_spec,
                    state_spec,
                    weights_spec,
                    vmem_spec,
                ),
                out_specs=(hbm_spec, hbm_spec, state_spec),
                scratch_shapes=scratch_shapes,
                input_output_aliases=input_output_aliases,
                compiler_params=pltpu.CompilerParams(
                    disable_bounds_checks=True,
                    vmem_limit_bytes=vmem_limit_bytes,
                ),
                name=f"{cfg.get_kernel_name()}_fp8epi",
                metadata=cfg.get_metadata(),
            )(
                precomputed_metadata,
                qkv_in,
                b_in,
                a_in,
                in_states,
                weights,
                norm_w,
            )
            return (xq_out, sc_2d[:, 0]), states_out

        y_struct = jax.ShapeDtypeStruct((padded_batch_size, n_v * d_v), jnp.bfloat16)
        y_out, states_out = pl.pallas_call(
            functools.partial(
                outer_kernel_bf16_epi,
                cfg=cfg,
                out_norm_eps=out_norm_eps,
                num_lanes=num_lanes,
                zero_tail_rows=zero_initialize_out,
            ),
            out_shape=(y_struct, in_states),
            in_specs=(
                metadata_spec,
                hbm_spec,
                hbm_spec,
                hbm_spec,
                state_spec,
                weights_spec,
                vmem_spec,
            ),
            out_specs=(hbm_spec, state_spec),
            scratch_shapes=scratch_shapes,
            input_output_aliases=input_output_aliases,
            compiler_params=pltpu.CompilerParams(
                disable_bounds_checks=True,
                vmem_limit_bytes=vmem_limit_bytes,
            ),
            name=f"{cfg.get_kernel_name()}_bf16epi",
            metadata=cfg.get_metadata(),
        )(
            precomputed_metadata,
            qkv_in,
            b_in,
            a_in,
            in_states,
            weights,
            norm_w,
        )
        return y_out, states_out

    # The first segment holds verify windows of up to `num_spec_tokens + 1`
    # tokens, or plain 1-token decodes without speculative decoding.
    if batched_only and prefill_only:
        raise ValueError("batched_only and prefill_only are mutually exclusive")

    row_align_2d = 16 if raw_act_dtype == jnp.bfloat16 else 8
    base_2d_ok = (
        not is_kda
        and batch_padding_size == 0
        and d_k % num_lanes == 0
        and d_v % num_lanes == 0
        and (qkv_cols == dim or dim % num_lanes == 0)
        and jnp.dtype(compute_precision) == jnp.float32
        and raw_act_dtype in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32))
        and a_raw.dtype == b_raw.dtype == qkv_raw.dtype
    )
    can_2d_per_seq = (
        base_2d_ok
        and not batched_only
        and padded_batch_size >= 1024
        and mixed_tile_size >= row_align_2d
        and mixed_tile_size % row_align_2d == 0
        and padded_batch_size % row_align_2d == 0
    )
    super_tile_size = mixed_tile_size * 4
    can_2d_super = (
        can_2d_per_seq
        and use_schur_tri_inv
        and kernel_size == 4
        and mixed_tile_size == 64
        and padded_batch_size >= super_tile_size
        and padded_batch_size % super_tile_size == 0
        and (
            2
            * super_tile_size
            * (dim * raw_act_dtype.itemsize + n_v * d_v * act_out_dtype.itemsize)
            + 5 * n_v * d_k * d_v * jnp.dtype(recurrent_dtype).itemsize
            <= int(0.60 * config.GDNConfig.get_vmem_limit_bytes(1))
        )
    )
    use_epi = out_norm_weight is not None
    use_fp8_epi = use_epi and emit_fp8_epilogue
    use_bf16_epi = use_epi and not emit_fp8_epilogue
    if use_epi:
        assert fallback_epilogue_fn is not None, (
            "fallback_epilogue_fn is required when out_norm_weight is set."
        )
        assert qkv_cols == dim + n_v * d_v, (
            f"Fused epilogue requires qkv width == {dim + n_v * d_v}, got {qkv_cols}."
        )
    epi_row_align = 32 if use_fp8_epi else 16
    epi_out_bytes = (
        (n_v * d_v + num_lanes * 4)
        if use_fp8_epi
        else (n_v * d_v * raw_act_dtype.itemsize)
    )
    can_2d_epi = (
        use_epi
        and can_2d_super
        and raw_act_dtype == jnp.bfloat16
        and jnp.dtype(recurrent_dtype) == jnp.float32
        and (n_v * d_v) % num_lanes == 0
        and out_norm_weight is not None
        and out_norm_weight.shape == (d_v,)
        and padded_batch_size % epi_row_align == 0
        and (
            2 * super_tile_size * (qkv_cols * raw_act_dtype.itemsize + epi_out_bytes)
            + 5 * n_v * d_k * d_v * 4
            <= int(0.65 * config.GDNConfig.get_vmem_limit_bytes(1))
        )
    )
    row_align_rt = epi_row_align if can_2d_epi else row_align_2d
    pack_tile_rows = super_tile_size if can_2d_super else mixed_tile_size
    pack_out_rows = padded_batch_size + 256
    pack_vmem_limit = config.GDNConfig.get_vmem_limit_bytes(1)
    pack_vmem_bytes = (
        (2 * (pack_tile_rows + 16) + 2 * pack_tile_rows + (pack_tile_rows + 8))
        * (dim + aligned_num_v_heads + (gate_dim + gate_padding_size))
        * raw_act_dtype.itemsize
    )
    can_pack_2d = (
        can_2d_per_seq
        and raw_act_dtype == jnp.bfloat16
        and row_align_2d == 16
        and dim % num_lanes == 0
        and pack_tile_rows >= 16
        and pack_tile_rows % 16 == 0
        and pack_vmem_bytes <= int(0.60 * pack_vmem_limit)
    )
    batched_tile_rows = decode_tile_size * window_size
    can_2d_batched = (
        base_2d_ok
        and not prefill_only
        and padded_batch_size >= 128
        and padded_batch_size <= num_seqs * window_size
        and batched_tile_rows >= row_align_2d
        and batched_tile_rows % row_align_2d == 0
        and padded_batch_size % batched_tile_rows == 0
    )

    def _pad_ba_2d(b_: jax.Array, a_: jax.Array) -> tuple[jax.Array, jax.Array]:
        if num_v_padding_size > 0:
            b_ = jnp.pad(b_, ((0, 0), (0, num_v_padding_size)))
        if gate_padding_size > 0:
            a_ = jnp.pad(a_, ((0, 0), (0, gate_padding_size)))
        return b_, a_

    # Opt-in N14a 1-phase deferred-replay GDN speculative verification (default
    # "off"). Lazy-imports kernels/gdn/v3/spec_deferred_replay.py so this hook
    # stays minimal and independent of the kernel module.
    deferred_mode = envs.TPU_GDN_SPEC_DEFERRED_REPLAY
    use_deferred_replay = False
    if (
        deferred_mode in ("wy", "rec")
        and replay_meta is not None
        and must_materialize is not None
        and not prefill_only
    ):
        rec_state_bytes = n_v * d_k * d_v * jnp.dtype(recurrent_dtype).itemsize
        min_replay_bytes = (
            8 * dim * raw_act_dtype.itemsize + 16 * aligned_num_v_heads * 4
        )
        dr_supported = (
            num_spec_tokens == 3
            and kernel_size == 4
            and not is_kda
            and batch_padding_size == 0
            and jnp.dtype(recurrent_dtype) == jnp.float32
            and jnp.dtype(conv_dtype) == jnp.float32
            and min_replay_bytes <= rec_state_bytes
        )
        if dr_supported:
            use_deferred_replay = True
        else:
            logger.info_once(
                "TPU_GDN_SPEC_DEFERRED_REPLAY=%s falling back to stock GDN "
                "(num_spec=%d, kernel_size=%d, is_kda=%s, rec=%s, conv=%s, "
                "replay_bytes=%d, state_bytes=%d).",
                deferred_mode,
                num_spec_tokens,
                kernel_size,
                is_kda,
                recurrent_dtype,
                conv_dtype,
                min_replay_bytes,
                rec_state_bytes,
            )

    if use_deferred_replay:
        from vllm_torchtpu.kernels.gdn.v3 import spec_deferred_replay

        logger.info_once(
            "TPU_GDN_SPEC_DEFERRED_REPLAY=%s active in fused_conv1d_gdn "
            "(K=%d, batch=%d, qkv_cols=%d, num_seqs=%d, is_shared=%s).",
            deferred_mode,
            num_spec_tokens,
            qkv.shape[0],
            qkv.shape[1],
            seq_lens.shape[0],
            is_shared,
        )

        assert replay_meta is not None and must_materialize is not None

        def _compute_dr_per_seq_meta(
            *,
            use_2d_act: bool = False,
            tile_size_override: int | None = None,
            sub_chunk_size: int = 0,
        ) -> memory_ref.MetadataRef:
            return metadata.compute_per_seq_metadata(
                cfg=_make_cfg(
                    config.GDNMode.PER_SEQ,
                    use_2d_act=use_2d_act,
                    tile_size_override=tile_size_override,
                    sub_chunk_size=sub_chunk_size,
                ),
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                state_indices=state_indices,
                read_offsets=read_offsets,
                start_seq=distribution[0],
                end_seq=distribution[-1],
                ckpt_indices=ckpt_indices,
                prefill_ckpt_offsets=prefill_ckpt_offsets,
                prefill_ckpt_indices=prefill_ckpt_indices,
            )

        # Hoist PER_SEQ metadata outside jax.lax.cond for non-batched_only
        # paths so XLA CSEs it once across all 48 layers. When the 2-D super-tile
        # runs as its own primary branch (`can_2d_per_seq and can_2d_super`), the
        # chunk=64 3-D fallback metadata is only needed inside `_exec_per_seq`, so
        # build it lazily inside branch 0 instead of eagerly on every prefill.
        dr_per_seq_metadata = None
        if not batched_only and not (can_2d_per_seq and can_2d_super):
            dr_per_seq_metadata = _compute_dr_per_seq_meta()

        def _run_deferred_batched(st_in, q_, b_, a_):
            # Keep zero_initialize_out intact (parity with _run_3d): 3-D
            # PER_SEQ runs with in_act=oa (zero_tail_rows=False), and enabling
            # outer_kernel tail-zeroing on num_tiles==0 would wipe decode rows.
            st_out, out_ = spec_deferred_replay.run_spec_deferred_replay_batched(
                q_,
                b_,
                a_,
                st_in,
                conv_weight_raw,
                conv_bias_raw,
                a_log,
                dt_bias,
                query_start_loc,
                state_indices,
                ckpt_indices,
                read_offsets,
                replay_meta,
                must_materialize,
                seq_lens,
                distribution[0],
                mode=deferred_mode,
                n_kq=n_kq,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                num_spec_tokens=num_spec_tokens,
                compute_precision=compute_precision,
                is_shared=is_shared,
                zero_initialize_out=zero_initialize_out,
            )
            return out_, st_out

        def _run_deferred_with_per_seq(st_in, q_, b_, a_):
            oa, os_raw = _run_deferred_batched(st_in, q_, b_, a_)
            if batched_only:
                return oa, os_raw

            def _exec_per_seq(a_in_, s_in_):
                # Cast/pad to 3-D float32 only inside PER_SEQ when non-2D
                # prefill/mixed tokens execute; deferred batched replay reads
                # 2-D activations zero-copy directly.
                q3_in = q_[:, :dim] if q_.shape[1] > dim else q_
                q3, b3, a3 = _prepare_3d_act(q3_in, b_, a_)
                s_k = (
                    s_in_
                    if is_shared
                    else (s_in_[0].reshape(-1, kernel_size - 1, 1, dim), s_in_[1])
                )
                oa2, os2 = call_kernel(
                    s_k,
                    a_in_,
                    config.GDNMode.PER_SEQ,
                    q3,
                    b3,
                    a3,
                    precomputed_metadata=(
                        dr_per_seq_metadata
                        if dr_per_seq_metadata is not None
                        else _compute_dr_per_seq_meta()
                    ),
                )
                if not is_shared and conv_state_shape is not None:
                    os2 = (os2[0].reshape(conv_state_shape), os2[1])
                return oa2, os2

            # At padded_batch_size > num_seqs * window_size, skip the nested
            # identity-passthrough lax.cond (matches N12b-gdn f9607b9f5f to
            # avoid XLA CopyInsertion full-pool copies on prefill buckets).
            if padded_batch_size > num_seqs * window_size:
                return _exec_per_seq(oa, os_raw)
            return jax.lax.cond(
                distribution[0] == distribution[-1],
                lambda a_in_, s_in_: (a_in_, s_in_),
                _exec_per_seq,
                oa,
                os_raw,
            )

        if can_2d_per_seq and not batched_only:
            seq_ids = jnp.arange(num_seqs + 1)
            d0 = distribution[0]
            d_end = distribution[-1]
            has_pf = d_end > d0
            is_pure_pf = jnp.logical_and(d0 == 0, has_pf)
            starts_ok_rt = _pf_starts_aligned(
                query_start_loc,
                distribution,
                seq_ids,
                row_align_rt,
                prefill_ckpt_offsets,
            )
            starts_ok_2d = (
                starts_ok_rt
                if row_align_rt == row_align_2d
                else _pf_starts_aligned(
                    query_start_loc,
                    distribution,
                    seq_ids,
                    row_align_2d,
                    prefill_ckpt_offsets,
                )
            )
            use_2d_per_seq_rt = jnp.logical_and(
                is_pure_pf, jnp.logical_and(query_start_loc[0] == 0, starts_ok_rt)
            )
            use_mixed_direct_2d_rt = jnp.logical_and(has_pf, starts_ok_2d)

            dr_per_seq_2d_metadata = (
                _compute_dr_per_seq_meta(
                    use_2d_act=True,
                    tile_size_override=super_tile_size,
                    sub_chunk_size=mixed_tile_size,
                )
                if can_2d_super
                else dr_per_seq_metadata
            )
            assert dr_per_seq_2d_metadata is not None
            dr_packed_2d_metadata = None
            dr_packed_total = None
            if can_pack_2d:
                dr_packed_2d_metadata, dr_packed_total = _build_packed_2d_metadata(
                    dr_per_seq_2d_metadata, padded_batch_size, row_align_2d
                )

            def _call_dr_2d_per_seq(st_in, in_act_, q_in, b_in, a_in, meta_):
                s_k = (
                    st_in
                    if is_shared
                    else (st_in[0].reshape(-1, kernel_size - 1, 1, dim), st_in[1])
                )
                oa2, os2 = call_kernel(
                    s_k,
                    in_act_,
                    config.GDNMode.PER_SEQ,
                    q_in,
                    b_in,
                    a_in,
                    use_2d_act=True,
                    tile_size_override=super_tile_size if can_2d_super else None,
                    sub_chunk_size=mixed_tile_size if can_2d_super else 0,
                    precomputed_metadata=meta_,
                )
                if not is_shared and conv_state_shape is not None:
                    os2 = (os2[0].reshape(conv_state_shape), os2[1])
                return oa2, os2

            def _run_pure_2d_per_seq(st_in, q_, b_, a_):
                bp, ap = _pad_ba_2d(b_, a_)
                return _call_dr_2d_per_seq(
                    st_in, None, q_, bp, ap, dr_per_seq_2d_metadata
                )

            def _run_mixed_2d_per_seq(st_in, q_, b_, a_):
                oa, os_raw = _run_deferred_batched(st_in, q_, b_, a_)
                bp, ap = _pad_ba_2d(b_, a_)
                return _call_dr_2d_per_seq(
                    os_raw, oa, q_, bp, ap, dr_per_seq_2d_metadata
                )

            def _run_packed_mixed_2d_per_seq(st_in, q_, b_, a_):
                assert dr_packed_2d_metadata is not None
                oa, os_raw = _run_deferred_batched(st_in, q_, b_, a_)
                bp, ap = _pad_ba_2d(b_, a_)
                qp, bp, ap = _pack_per_seq_qba_2d(
                    q_,
                    bp,
                    ap,
                    dr_packed_2d_metadata,
                    dim=dim,
                    tile_rows=pack_tile_rows,
                    out_rows=pack_out_rows,
                    vmem_limit_bytes=pack_vmem_limit,
                )
                return _call_dr_2d_per_seq(
                    os_raw, oa, qp, bp, ap, dr_packed_2d_metadata
                )

            def _run_packed_pure_2d_per_seq(st_in, q_, b_, a_):
                assert dr_packed_2d_metadata is not None
                bp, ap = _pad_ba_2d(b_, a_)
                qp, bp, ap = _pack_per_seq_qba_2d(
                    q_,
                    bp,
                    ap,
                    dr_packed_2d_metadata,
                    dim=dim,
                    tile_rows=pack_tile_rows,
                    out_rows=pack_out_rows,
                    vmem_limit_bytes=pack_vmem_limit,
                )
                return _call_dr_2d_per_seq(
                    st_in, None, qp, bp, ap, dr_packed_2d_metadata
                )

            if can_pack_2d:
                assert dr_packed_total is not None
                pack_fits = dr_packed_total <= pack_out_rows
                use_packed_pure_rt = jnp.logical_and(
                    is_pure_pf, jnp.logical_and(query_start_loc[0] == 0, pack_fits)
                )
                use_packed_mixed_rt = jnp.logical_and(has_pf, pack_fits)
                branch_idx = jnp.where(
                    use_2d_per_seq_rt,
                    1,
                    jnp.where(
                        use_mixed_direct_2d_rt,
                        2,
                        jnp.where(
                            use_packed_pure_rt,
                            4,
                            jnp.where(use_packed_mixed_rt, 3, 0),
                        ),
                    ),
                )
                base_branches: tuple[Callable[..., Any], ...] = (
                    _run_deferred_with_per_seq,
                    _run_pure_2d_per_seq,
                    _run_mixed_2d_per_seq,
                    _run_packed_mixed_2d_per_seq,
                    _run_packed_pure_2d_per_seq,
                )
            else:
                branch_idx = jnp.where(
                    use_2d_per_seq_rt,
                    1,
                    jnp.where(use_mixed_direct_2d_rt, 2, 0),
                )
                base_branches = (
                    _run_deferred_with_per_seq,
                    _run_pure_2d_per_seq,
                    _run_mixed_2d_per_seq,
                )

            if can_2d_epi:
                assert out_norm_weight is not None and fallback_epilogue_fn is not None

                def _run_pure_2d_per_seq_epi(st_in, q_, b_, a_):
                    b_, a_ = _pad_ba_2d(b_, a_)
                    s_k = (
                        st_in
                        if is_shared
                        else (st_in[0].reshape(-1, kernel_size - 1, 1, dim), st_in[1])
                    )
                    epi_res, os2 = call_kernel_epi(
                        s_k,
                        q_,
                        b_,
                        a_,
                        out_norm_weight,
                        tile_size_override=super_tile_size,
                        sub_chunk_size=mixed_tile_size,
                        precomputed_metadata=dr_per_seq_2d_metadata,
                        emit_fp8=emit_fp8_epilogue,
                    )
                    if not is_shared and conv_state_shape is not None:
                        os2 = (os2[0].reshape(conv_state_shape), os2[1])
                    return epi_res, os2

                def _run_unaligned_pure_2d_per_seq_epi(st_in, q_, b_, a_):
                    b_, a_ = _pad_ba_2d(b_, a_)
                    s_k = (
                        st_in
                        if is_shared
                        else (st_in[0].reshape(-1, kernel_size - 1, 1, dim), st_in[1])
                    )
                    epi_res, os2 = _call_bf16_epi_unaligned(
                        _make_cfg(
                            config.GDNMode.PER_SEQ,
                            use_2d_act=True,
                            tile_size_override=super_tile_size,
                            sub_chunk_size=mixed_tile_size,
                        ),
                        dr_per_seq_2d_metadata,
                        s_k,
                        q_,
                        b_,
                        a_,
                        weights,
                        out_norm_weight,
                        None,
                        out_norm_eps=out_norm_eps,
                        num_lanes=num_lanes,
                        zero_initialize_out=zero_initialize_out,
                    )
                    if not is_shared and conv_state_shape is not None:
                        os2 = (os2[0].reshape(conv_state_shape), os2[1])
                    return epi_res, os2

                def _run_unaligned_mixed_2d_per_seq_epi(st_in, q_, b_, a_):
                    oa_dec, os_raw = _run_deferred_batched(st_in, q_, b_, a_)
                    dec_cap = min(
                        padded_batch_size,
                        pl.cdiv(num_seqs * window_size, 16) * 16,
                    )
                    y_dec = fallback_epilogue_fn(
                        oa_dec.reshape(padded_batch_size, -1)[:dec_cap],
                        q_[:dec_cap],
                        out_norm_weight,
                    )
                    base_y = (
                        jnp.pad(y_dec, ((0, padded_batch_size - dec_cap), (0, 0)))
                        if dec_cap < padded_batch_size
                        else y_dec
                    )
                    b_, a_ = _pad_ba_2d(b_, a_)
                    s_k = (
                        os_raw
                        if is_shared
                        else (os_raw[0].reshape(-1, kernel_size - 1, 1, dim), os_raw[1])
                    )
                    epi_res, os2 = _call_bf16_epi_unaligned(
                        _make_cfg(
                            config.GDNMode.PER_SEQ,
                            use_2d_act=True,
                            tile_size_override=super_tile_size,
                            sub_chunk_size=mixed_tile_size,
                        ),
                        dr_per_seq_2d_metadata,
                        s_k,
                        q_,
                        b_,
                        a_,
                        weights,
                        out_norm_weight,
                        base_y,
                        out_norm_eps=out_norm_eps,
                        num_lanes=num_lanes,
                        zero_initialize_out=False,
                    )
                    if not is_shared and conv_state_shape is not None:
                        os2 = (os2[0].reshape(conv_state_shape), os2[1])
                    return epi_res, os2

                def _wrap_epi(fn):
                    def _wrapped(st_in, q_, b_, a_):
                        oa, os_raw = fn(st_in, q_, b_, a_)
                        epi_res = fallback_epilogue_fn(
                            oa.reshape(padded_batch_size, -1), q_, out_norm_weight
                        )
                        return epi_res, os_raw

                    return _wrapped

                if use_bf16_epi:
                    epi_branches = tuple(
                        _run_pure_2d_per_seq_epi
                        if i == 1
                        else (
                            _run_unaligned_mixed_2d_per_seq_epi
                            if i in (2, 3)
                            else (
                                _run_unaligned_pure_2d_per_seq_epi
                                if i == 4
                                else _wrap_epi(fn)
                            )
                        )
                        for i, fn in enumerate(base_branches)
                    )
                else:
                    epi_branches = tuple(
                        _run_pure_2d_per_seq_epi if i == 1 else _wrap_epi(fn)
                        for i, fn in enumerate(base_branches)
                    )
                epi_out, out_states = jax.lax.switch(
                    branch_idx,
                    epi_branches,
                    states_raw,
                    qkv_raw,
                    b_raw,
                    a_raw,
                )
                if use_bf16_epi:
                    return out_states, epi_out[:batch_size]
                return out_states, (epi_out[0][:batch_size], epi_out[1][:batch_size])

            out_act, out_states = jax.lax.switch(
                branch_idx,
                base_branches,
                states_raw,
                qkv_raw,
                b_raw,
                a_raw,
            )
        else:
            out_act, out_states = _run_deferred_with_per_seq(
                states_raw, qkv_raw, b_raw, a_raw
            )
        out_2d = out_act.reshape(padded_batch_size, -1)[:batch_size]
        if use_epi:
            assert out_norm_weight is not None and fallback_epilogue_fn is not None
            return out_states, fallback_epilogue_fn(out_2d, qkv_raw, out_norm_weight)
        return out_states, out_2d

    if can_2d_per_seq or can_2d_batched:
        # Compute metadata outside jax.lax.cond/switch so XLA CSEs the
        # s32[batch] gathers once across all layers instead of 48x per step.
        per_seq_metadata = None
        if can_2d_per_seq:
            per_seq_metadata = metadata.compute_per_seq_metadata(
                cfg=_make_cfg(config.GDNMode.PER_SEQ),
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                state_indices=state_indices,
                read_offsets=read_offsets,
                start_seq=distribution[0],
                end_seq=distribution[-1],
                ckpt_indices=ckpt_indices,
                prefill_ckpt_offsets=prefill_ckpt_offsets,
                prefill_ckpt_indices=prefill_ckpt_indices,
            )
            seq_ids = jnp.arange(num_seqs + 1)
            starts_ok = jnp.logical_and(
                query_start_loc[0] == 0,
                jnp.all(
                    (
                        jnp.where(seq_ids < distribution[-1], query_start_loc, 0)
                        % row_align_rt
                    )
                    == 0
                ),
            )
            if prefill_ckpt_offsets is not None:
                starts_ok = jnp.logical_and(
                    starts_ok,
                    jnp.all(
                        jnp.where(
                            prefill_ckpt_offsets >= 0,
                            (prefill_ckpt_offsets % row_align_rt) == 0,
                            True,
                        )
                    ),
                )
            use_2d_per_seq_rt = jnp.logical_and(
                jnp.logical_and(distribution[0] == 0, distribution[-1] > 0), starts_ok
            )

            per_seq_2d_metadata = (
                metadata.compute_per_seq_metadata(
                    cfg=_make_cfg(
                        config.GDNMode.PER_SEQ,
                        use_2d_act=True,
                        tile_size_override=super_tile_size,
                        sub_chunk_size=mixed_tile_size,
                    ),
                    seq_lens=seq_lens,
                    query_start_loc=query_start_loc,
                    state_indices=state_indices,
                    read_offsets=read_offsets,
                    start_seq=distribution[0],
                    end_seq=distribution[-1],
                    ckpt_indices=ckpt_indices,
                    prefill_ckpt_offsets=prefill_ckpt_offsets,
                    prefill_ckpt_indices=prefill_ckpt_indices,
                )
                if can_2d_super
                else per_seq_metadata
            )

            per_seq_packed_metadata = None
            use_packed_2d_per_seq_rt = jnp.bool_(False)
            if can_pack_2d:
                per_seq_packed_metadata, per_seq_packed_total = (
                    _build_packed_2d_metadata(
                        per_seq_2d_metadata, padded_batch_size, row_align_2d
                    )
                )
                use_packed_2d_per_seq_rt = jnp.logical_and(
                    jnp.logical_and(distribution[0] == 0, distribution[-1] > 0),
                    jnp.logical_and(
                        query_start_loc[0] == 0,
                        per_seq_packed_total <= pack_out_rows,
                    ),
                )

            def _run_2d_per_seq(st_in, q_, b_, a_):
                b_, a_ = _pad_ba_2d(b_, a_)
                return call_kernel(
                    st_in,
                    None,
                    config.GDNMode.PER_SEQ,
                    q_,
                    b_,
                    a_,
                    use_2d_act=True,
                    tile_size_override=super_tile_size if can_2d_super else None,
                    sub_chunk_size=mixed_tile_size if can_2d_super else 0,
                    precomputed_metadata=per_seq_2d_metadata,
                )

            def _run_packed_2d_per_seq(st_in, q_, b_, a_):
                assert per_seq_packed_metadata is not None
                bp, ap = _pad_ba_2d(b_, a_)
                qp, bp, ap = _pack_per_seq_qba_2d(
                    q_,
                    bp,
                    ap,
                    per_seq_packed_metadata,
                    dim=dim,
                    tile_rows=pack_tile_rows,
                    out_rows=pack_out_rows,
                    vmem_limit_bytes=pack_vmem_limit,
                )
                return call_kernel(
                    st_in,
                    None,
                    config.GDNMode.PER_SEQ,
                    qp,
                    bp,
                    ap,
                    use_2d_act=True,
                    tile_size_override=super_tile_size if can_2d_super else None,
                    sub_chunk_size=mixed_tile_size if can_2d_super else 0,
                    precomputed_metadata=per_seq_packed_metadata,
                )

        batched_metadata = None
        if can_2d_batched:
            batched_metadata = metadata.compute_batched_seq_metadata(
                cfg=_make_cfg(config.GDNMode.BATCHED),
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                state_indices=state_indices,
                read_offsets=read_offsets,
                end_seq=distribution[0],
                ckpt_indices=ckpt_indices,
            )
            seq_ids_b = jnp.arange(num_seqs)
            d0 = distribution[0]
            batched_starts_ok = jnp.all(
                jnp.where(
                    seq_ids_b < d0,
                    query_start_loc[:-1] == seq_ids_b * window_size,
                    True,
                )
            )
            use_2d_batched_rt = jnp.logical_and(
                jnp.logical_and(d0 > 0, d0 <= padded_batch_size // window_size),
                batched_starts_ok,
            )
            if not batched_only:
                use_2d_batched_rt = jnp.logical_and(
                    use_2d_batched_rt, d0 == distribution[-1]
                )

            def _run_2d_batched(st_in, q_, b_, a_):
                b_, a_ = _pad_ba_2d(b_, a_)
                return call_kernel(
                    st_in,
                    None,
                    config.GDNMode.BATCHED,
                    q_,
                    b_,
                    a_,
                    use_2d_act=True,
                    precomputed_metadata=batched_metadata,
                )

        def _run_3d(st_in, q_, b_, a_):
            q3_in = q_[:, :dim] if q_.shape[1] > dim else q_
            q3, b3, a3 = _prepare_3d_act(q3_in, b_, a_)
            oa, os = None, st_in
            if not prefill_only:
                oa, os = call_kernel(
                    os,
                    None,
                    config.GDNMode.BATCHED,
                    q3,
                    b3,
                    a3,
                    precomputed_metadata=batched_metadata,
                )
            if not batched_only:
                if (
                    prefill_only
                    or padded_batch_size < 128
                    or padded_batch_size > num_seqs * window_size
                ):
                    oa, os = call_kernel(
                        os,
                        oa,
                        config.GDNMode.PER_SEQ,
                        q3,
                        b3,
                        a3,
                        precomputed_metadata=per_seq_metadata,
                    )
                else:
                    oa, os = jax.lax.cond(
                        distribution[0] == distribution[-1],
                        lambda a_in_, s_in_: (a_in_, s_in_),
                        lambda a_in_, s_in_: call_kernel(
                            s_in_,
                            a_in_,
                            config.GDNMode.PER_SEQ,
                            q3,
                            b3,
                            a3,
                            precomputed_metadata=per_seq_metadata,
                        ),
                        oa,
                        os,
                    )
            return oa, os

        if can_2d_epi:
            assert out_norm_weight is not None and fallback_epilogue_fn is not None

            def _run_2d_per_seq_epi(st_in, q_, b_, a_):
                b_, a_ = _pad_ba_2d(b_, a_)
                return call_kernel_epi(
                    st_in,
                    q_,
                    b_,
                    a_,
                    out_norm_weight,
                    tile_size_override=super_tile_size,
                    sub_chunk_size=mixed_tile_size,
                    precomputed_metadata=per_seq_2d_metadata,
                    emit_fp8=emit_fp8_epilogue,
                )

            def _run_3d_epi(st_in, q_, b_, a_):
                oa, os = _run_3d(st_in, q_, b_, a_)
                return (
                    fallback_epilogue_fn(
                        oa.reshape(padded_batch_size, -1), q_, out_norm_weight
                    ),
                    os,
                )

            def _run_packed_2d_per_seq_epi(st_in, q_, b_, a_):
                if use_bf16_epi:
                    b_, a_ = _pad_ba_2d(b_, a_)
                    return _call_bf16_epi_unaligned(
                        _make_cfg(
                            config.GDNMode.PER_SEQ,
                            use_2d_act=True,
                            tile_size_override=super_tile_size,
                            sub_chunk_size=mixed_tile_size,
                        ),
                        per_seq_2d_metadata,
                        st_in,
                        q_,
                        b_,
                        a_,
                        weights,
                        out_norm_weight,
                        None,
                        out_norm_eps=out_norm_eps,
                        num_lanes=num_lanes,
                        zero_initialize_out=zero_initialize_out,
                    )
                oa, os = _run_packed_2d_per_seq(st_in, q_, b_, a_)
                return (
                    fallback_epilogue_fn(
                        oa.reshape(padded_batch_size, -1), q_, out_norm_weight
                    ),
                    os,
                )

            if can_2d_batched:

                def _run_2d_batched_epi(st_in, q_, b_, a_):
                    oa, os = _run_2d_batched(st_in, q_, b_, a_)
                    return (
                        fallback_epilogue_fn(
                            oa.reshape(padded_batch_size, -1), q_, out_norm_weight
                        ),
                        os,
                    )

                if can_pack_2d:
                    branch_idx = jnp.where(
                        use_2d_per_seq_rt,
                        1,
                        jnp.where(
                            use_2d_batched_rt,
                            2,
                            jnp.where(use_packed_2d_per_seq_rt, 3, 0),
                        ),
                    )
                    branches_nd: tuple[Callable[..., Any], ...] = (
                        _run_3d_epi,
                        _run_2d_per_seq_epi,
                        _run_2d_batched_epi,
                        _run_packed_2d_per_seq_epi,
                    )
                else:
                    branch_idx = jnp.where(
                        use_2d_per_seq_rt, 1, jnp.where(use_2d_batched_rt, 2, 0)
                    )
                    branches_nd = (
                        _run_3d_epi,
                        _run_2d_per_seq_epi,
                        _run_2d_batched_epi,
                    )
                out_act, out_states = jax.lax.switch(
                    branch_idx,
                    branches_nd,
                    states,
                    qkv_raw,
                    b_raw,
                    a_raw,
                )
            elif can_pack_2d:
                branch_idx = jnp.where(
                    use_2d_per_seq_rt,
                    1,
                    jnp.where(use_packed_2d_per_seq_rt, 2, 0),
                )
                out_act, out_states = jax.lax.switch(
                    branch_idx,
                    (_run_3d_epi, _run_2d_per_seq_epi, _run_packed_2d_per_seq_epi),
                    states,
                    qkv_raw,
                    b_raw,
                    a_raw,
                )
            else:
                out_act, out_states = jax.lax.cond(
                    use_2d_per_seq_rt,
                    _run_2d_per_seq_epi,
                    _run_3d_epi,
                    states,
                    qkv_raw,
                    b_raw,
                    a_raw,
                )
        elif can_2d_per_seq and can_2d_batched:
            if can_pack_2d:
                branch_idx = jnp.where(
                    use_2d_per_seq_rt,
                    1,
                    jnp.where(
                        use_2d_batched_rt,
                        2,
                        jnp.where(use_packed_2d_per_seq_rt, 3, 0),
                    ),
                )
                branches_nd = (
                    _run_3d,
                    _run_2d_per_seq,
                    _run_2d_batched,
                    _run_packed_2d_per_seq,
                )
            else:
                branch_idx = jnp.where(
                    use_2d_per_seq_rt, 1, jnp.where(use_2d_batched_rt, 2, 0)
                )
                branches_nd = (_run_3d, _run_2d_per_seq, _run_2d_batched)
            out_act, out_states = jax.lax.switch(
                branch_idx,
                branches_nd,
                states,
                qkv_raw,
                b_raw,
                a_raw,
            )
        elif can_2d_per_seq:
            if can_pack_2d:
                branch_idx = jnp.where(
                    use_2d_per_seq_rt,
                    1,
                    jnp.where(use_packed_2d_per_seq_rt, 2, 0),
                )
                out_act, out_states = jax.lax.switch(
                    branch_idx,
                    (_run_3d, _run_2d_per_seq, _run_packed_2d_per_seq),
                    states,
                    qkv_raw,
                    b_raw,
                    a_raw,
                )
            else:
                out_act, out_states = jax.lax.cond(
                    use_2d_per_seq_rt,
                    _run_2d_per_seq,
                    _run_3d,
                    states,
                    qkv_raw,
                    b_raw,
                    a_raw,
                )
        else:
            out_act, out_states = jax.lax.cond(
                use_2d_batched_rt,
                _run_2d_batched,
                _run_3d,
                states,
                qkv_raw,
                b_raw,
                a_raw,
            )
    else:
        q3_in = qkv_raw[:, :dim] if qkv_cols > dim else qkv_raw
        q3, b3, a3 = _prepare_3d_act(q3_in, b_raw, a_raw)
        out_act, out_states = None, states
        if not prefill_only:
            out_act, out_states = call_kernel(
                out_states, None, config.GDNMode.BATCHED, q3, b3, a3
            )
        if not batched_only:
            if (
                prefill_only
                or padded_batch_size < 128
                or padded_batch_size > num_seqs * window_size
            ):
                out_act, out_states = call_kernel(
                    out_states, out_act, config.GDNMode.PER_SEQ, q3, b3, a3
                )
            else:
                out_act, out_states = jax.lax.cond(
                    distribution[0] == distribution[-1],
                    lambda a_in_, s_in_: (a_in_, s_in_),
                    lambda a_in_, s_in_: call_kernel(
                        s_in_, a_in_, config.GDNMode.PER_SEQ, q3, b3, a3
                    ),
                    out_act,
                    out_states,
                )

    if conv_state_shape is not None:
        out_states = (out_states[0].reshape(conv_state_shape), out_states[1])
    if recurrent_state_shape is not None:
        out_states = (out_states[0], out_states[1].reshape(recurrent_state_shape))
    if can_2d_epi:
        if use_bf16_epi:
            return out_states, out_act[:batch_size]
        return out_states, (out_act[0][:batch_size], out_act[1][:batch_size])
    out_act = out_act.reshape(padded_batch_size, -1)[:batch_size]
    if use_epi:
        assert out_norm_weight is not None and fallback_epilogue_fn is not None
        return out_states, fallback_epilogue_fn(out_act, qkv_raw, out_norm_weight)
    return out_states, out_act
