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
"""Pure-JAX reference for Gemma 4 dense FP8 decode over 4D shared KV pools.

Matches vLLM v0.34.0 `Gemma4ForCausalLM`, `Gemma4RotaryEmbedding`,
`vllm_torchtpu.layers.adapter.ir_ops.rms_norm`, `rotary_embedding.py`
(FP32 rotation on BF16-rounded cos/sin), and `PallasBatchedRPAAttentionBackend`
4D shared-pool `HEAD_ALONG_SUBLANE` packing (`attention.py`).
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax import lax

from .config import ActMode, Gemma4MKGeometry, KVLayout, KVPoolSpec

BF16 = jnp.bfloat16
F32 = jnp.float32
FP8 = jnp.float8_e4m3fn
FP8_MAX = 448.0


def rms_norm_ref(x: jax.Array, w: jax.Array | None, eps: float) -> jax.Array:
    """TPU IR-op RMSNorm: FP32 normalize + FP32 weight multiply, cast to BF16."""
    xf = x.astype(F32)
    inv = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(eps))
    y = xf * inv
    if w is not None:
        y = y * w.astype(F32)
    return y.astype(BF16)


def quantize_fp8_per_row_ref(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Dynamic per-token symmetric FP8 E4M3 quantization (matches `util.py`)."""
    amax = jnp.max(jnp.abs(x), axis=-1, keepdims=True).astype(F32)
    scale = amax * jnp.float32(1.0 / FP8_MAX)
    scale = jnp.where(scale == 0.0, jnp.float32(1.0), scale)
    xq = jnp.clip(x.astype(F32) * (jnp.float32(1.0) / scale), -FP8_MAX, FP8_MAX)
    return xq.astype(FP8), scale


def fp8_linear_ref(
    x: jax.Array,
    w_kn: jax.Array,
    w_scale: jax.Array,
    *,
    act_mode: ActMode = ActMode.W8A8,
    high_precision: bool = False,
) -> jax.Array:
    """Per-channel FP8 linear `x [B, K] @ w_kn [K, N]` -> `[B, N]` BF16."""
    prec = lax.Precision.HIGHEST if high_precision else lax.Precision.DEFAULT
    if act_mode == ActMode.W8A16:
        lhs = x.astype(F32) if high_precision else x.astype(BF16)
        rhs = w_kn.astype(F32) if high_precision else w_kn
        y = lax.dot_general(
            lhs,
            rhs,
            (((1,), (0,)), ((), ())),
            precision=prec,
            preferred_element_type=F32,
        )
        return (y * w_scale.astype(F32)[None, :]).astype(BF16)
    xq, xs = quantize_fp8_per_row_ref(x.astype(BF16))
    if high_precision:
        lhs, rhs = xq.astype(F32), w_kn.astype(F32)
    elif act_mode == ActMode.W8A8_BF16_LHS:
        lhs, rhs = xq.astype(BF16), w_kn
    else:
        lhs, rhs = xq, w_kn
    y = lax.dot_general(
        lhs,
        rhs,
        (((1,), (0,)), ((), ())),
        precision=prec,
        preferred_element_type=F32,
    )
    return (y * xs * w_scale.astype(F32)[None, :]).astype(BF16)


def rope_cos_sin_ref(
    positions: jax.Array,
    *,
    head_dim: int,
    rope_angles: int,
    theta: float,
) -> tuple[jax.Array, jax.Array]:
    """Compute BF16-rounded `(cos, sin)` of shape `[B, head_dim // 2]`."""
    half = head_dim // 2
    exp = jnp.arange(0, 2 * rope_angles, 2, dtype=F32) / jnp.float32(head_dim)
    inv = jnp.float32(1.0) / (jnp.float32(theta) ** exp)
    if rope_angles < half:
        inv = jnp.concatenate([inv, jnp.zeros((half - rope_angles,), dtype=F32)])
    ang = positions.astype(F32)[:, None] * inv[None, :]
    return jnp.cos(ang).astype(BF16), jnp.sin(ang).astype(BF16)


def apply_neox_rope_ref(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    """Apply NeoX RoPE in FP32 on `x [B, H, D]` with `cos/sin [B, D // 2]`."""
    half = x.shape[-1] // 2
    x1 = x[..., :half].astype(F32)
    x2 = x[..., half:].astype(F32)
    c = cos[:, None, :].astype(F32)
    s = sin[:, None, :].astype(F32)
    o1 = (x1 * c - x2 * s).astype(BF16)
    o2 = (x2 * c + x1 * s).astype(BF16)
    return jnp.concatenate([o1, o2], axis=-1)


def gelu_tanh_and_mul_ref(gate: jax.Array, up: jax.Array) -> jax.Array:
    """Matches `GeluAndMul(approximate='tanh')` on BF16 inputs."""
    g = jax.nn.gelu(gate.astype(F32), approximate=True).astype(BF16)
    return (g * up.astype(BF16)).astype(BF16)


def reshape_pool_to_native(pool: jax.Array, n_packs: int, head_dim: int) -> jax.Array:
    """Exact mirror of `attention._reshape_packed_kv_cache` for 4D pools."""
    nb, page_size, pack, wpr = pool.shape
    assert pack == 4
    wpt = n_packs * head_dim
    tpr = wpr // wpt
    p5 = pool.reshape(nb, page_size, 1, pack, wpr)
    packed = p5.transpose(3, 0, 1, 2, 4)
    return packed.reshape(pack, nb * tpr, page_size, n_packs, head_dim).transpose(
        1, 2, 3, 0, 4
    )


def reshape_native_to_pool(
    native: jax.Array, pool_shape: tuple[int, int, int, int]
) -> jax.Array:
    """Inverse of `reshape_pool_to_native`."""
    nb, page_size, pack, wpr = pool_shape
    packed = native.transpose(3, 0, 1, 2, 4)
    return (
        packed.reshape(pack, nb, page_size, 1, wpr)
        .transpose(1, 2, 3, 0, 4)
        .reshape(pool_shape)
    )


def pack_kv_token_native(k_fp8: jax.Array, v_fp8: jax.Array, n_packs: int) -> jax.Array:
    """Pack `[nkv, hd]` FP8 K and V into `[n_packs, 4, hd]` FP8."""
    nkv, hd = k_fp8.shape
    kv = jnp.concatenate([k_fp8, v_fp8], axis=-1).reshape(2 * nkv, hd)
    pad = n_packs * 4 - 2 * nkv
    if pad > 0:
        kv = jnp.pad(kv, ((0, pad), (0, 0)))
    return kv.reshape(n_packs, 4, hd)


def paged_gqa_decode_ref(
    q: jax.Array,  # [B, nh, hd] bf16
    k_new: jax.Array,  # [B, nkv, hd] bf16
    v_new: jax.Array,  # [B, nkv, hd] bf16
    pool: jax.Array,  # [nb, P, 4, wpr] fp8
    block_table: jax.Array,  # [B, max_pages] int32
    seq_lens: jax.Array,  # [B] int32 (includes new token)
    num_reqs: int,
    *,
    table_scale: int,
    sliding_window: int | None,
    sm_scale: float = 1.0,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    layout: KVLayout = KVLayout.NHD,
    tokens_per_req: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """Reference uniform `T`-token decode/verify attention over a 4D KV pool."""
    b_sz, nh, hd = q.shape
    nkv = k_new.shape[1]
    g_rep = nh // nkv
    q_len = tokens_per_req
    out = jnp.zeros((b_sz, nh, hd), dtype=BF16)

    if layout == KVLayout.HND:
        nb, pool_wpt, pack, page_size = pool.shape
        assert pack == 4
        pd = hd // 4
        wpt = 2 * nkv * pd
        ppp = pool_wpt // wpt
        native = pool.reshape(nb * ppp, 2 * nkv, pd, 4, page_size)
        for b in range(num_reqs):
            slen = int(seq_lens[b])
            if slen < q_len:
                continue
            pos0 = slen - q_len
            for u in range(q_len):
                row = b * q_len + u
                pos = pos0 + u
                kn = jnp.clip(
                    k_new[row].astype(F32) / k_scale, -FP8_MAX, FP8_MAX
                ).astype(FP8)
                vn = jnp.clip(
                    v_new[row].astype(F32) / v_scale, -FP8_MAX, FP8_MAX
                ).astype(FP8)
                kv_tok = jnp.concatenate([kn, vn], axis=-1).reshape(2 * nkv, pd, 4)
                kp_new = int(block_table[b, pos // page_size]) * table_scale
                off_new = pos % page_size
                native = native.at[kp_new, :, :, :, off_new].set(kv_tok)
                if u == q_len - 1 and off_new + 1 < page_size:
                    native = native.at[kp_new, :, :, :, off_new + 1 :].set(
                        jnp.zeros((2 * nkv, pd, 4, page_size - off_new - 1), dtype=FP8)
                    )
                t_start = (
                    0 if sliding_window is None else max(0, pos - sliding_window + 1)
                )
                tok_ids = jnp.arange(t_start, pos + 1, dtype=jnp.int32)
                kps = block_table[b, tok_ids // page_size] * table_scale
                offs = tok_ids % page_size
                kv_toks = native[kps, :, :, :, offs].reshape(
                    pos + 1 - t_start, 2 * nkv, hd
                )
                ks = kv_toks[:, 0::2, :].astype(F32) * k_scale
                vs = kv_toks[:, 1::2, :].astype(F32) * v_scale
                qb = q[row].reshape(nkv, g_rep, hd).astype(F32)
                scores = jnp.einsum(
                    "hgd,shd->hgs", qb, ks, precision=lax.Precision.HIGHEST
                ) * jnp.float32(sm_scale)
                probs = jax.nn.softmax(scores, axis=-1)
                ob = jnp.einsum(
                    "hgs,shd->hgd", probs, vs, precision=lax.Precision.HIGHEST
                ).reshape(nh, hd)
                out = out.at[row].set(ob.astype(BF16))
        return out, native.reshape(pool.shape)

    n_packs = (2 * nkv + 3) // 4
    page_size = pool.shape[1]
    native = reshape_pool_to_native(pool, n_packs, hd)

    for b in range(num_reqs):
        slen = int(seq_lens[b])
        if slen < q_len:
            continue
        pos0 = slen - q_len
        for u in range(q_len):
            row = b * q_len + u
            pos = pos0 + u
            kn = jnp.clip(k_new[row].astype(F32) / k_scale, -FP8_MAX, FP8_MAX).astype(
                FP8
            )
            vn = jnp.clip(v_new[row].astype(F32) / v_scale, -FP8_MAX, FP8_MAX).astype(
                FP8
            )
            lp_new = pos // page_size
            off_new = pos % page_size
            kp_new = int(block_table[b, lp_new]) * table_scale
            native = native.at[kp_new, off_new].set(
                pack_kv_token_native(kn, vn, n_packs)
            )
            t_start = 0 if sliding_window is None else max(0, pos - sliding_window + 1)
            tok_ids = jnp.arange(t_start, pos + 1, dtype=jnp.int32)
            lps = tok_ids // page_size
            offs = tok_ids % page_size
            kps = block_table[b, lps] * table_scale
            kv_toks = native[kps, offs].reshape(pos + 1 - t_start, n_packs * 4, hd)
            ks = kv_toks[:, 0 : 2 * nkv : 2, :].astype(F32) * k_scale
            vs = kv_toks[:, 1 : 2 * nkv : 2, :].astype(F32) * v_scale
            qb = q[row].reshape(nkv, g_rep, hd).astype(F32)
            scores = jnp.einsum(
                "hgd,shd->hgs", qb, ks, precision=lax.Precision.HIGHEST
            ) * jnp.float32(sm_scale)
            probs = jax.nn.softmax(scores, axis=-1)
            ob = jnp.einsum(
                "hgs,shd->hgd", probs, vs, precision=lax.Precision.HIGHEST
            ).reshape(nh, hd)
            out = out.at[row].set(ob.astype(BF16))

    return out, reshape_native_to_pool(native, pool.shape)


def gemma4_decode_ref_tp(
    hidden: jax.Array,  # [B, H] bf16 (replicated across TP ranks)
    positions: jax.Array,  # [B] int32
    seq_lens: jax.Array,  # [B] int32
    num_reqs: int,
    block_tables: jax.Array,  # [num_groups, B, max_pages] int32
    rank_weights: Sequence[dict[str, object]],
    rank_pools: Sequence[list[jax.Array]],
    geom: Gemma4MKGeometry,
    pool_spec: KVPoolSpec,
    *,
    act_mode: ActMode = ActMode.W8A8,
    high_precision: bool = True,
    k_scales: Sequence[float] | None = None,
    v_scales: Sequence[float] | None = None,
    tokens_per_req: int = 1,
) -> tuple[jax.Array, list[list[jax.Array]]]:
    """Multi-rank TP reference over `geom.num_layers` Gemma 4 decoder layers.

    `rank_weights[r]` holds:
      - `qkv_s`, `o_s`: lists of len `num_sliding_layers`
      - `qkv_g`, `o_g`: lists of len `num_global_layers`
      - `gu`, `dn`: lists of len `num_layers`
      - `smalls`: `[num_layers, 1, S]` f32
      - `final_norm`: `[1, H]` f32
    """
    tp = geom.tp_size
    lay = geom.smalls_layout
    h_dim = geom.hidden_size
    b_sz = hidden.shape[0]
    pools = [[p for p in rp] for rp in rank_pools]
    cos_s, sin_s = rope_cos_sin_ref(
        positions,
        head_dim=geom.head_dim_sliding,
        rope_angles=geom.rope_angles_sliding,
        theta=geom.rope_theta_sliding,
    )
    cos_g, sin_g = rope_cos_sin_ref(
        positions,
        head_dim=geom.head_dim_global,
        rope_angles=geom.rope_angles_global,
        theta=geom.rope_theta_global,
    )
    res = hidden.astype(BF16)
    s_idx = 0
    g_idx = 0
    for l_idx in range(geom.num_layers):
        is_g = geom.layer_is_global[l_idx]
        p_idx = pool_spec.layer_to_pool[l_idx]
        grp = pool_spec.layer_to_group[l_idx]
        bt = block_tables[grp]
        ks = 1.0 if k_scales is None else float(k_scales[l_idx])
        vs = 1.0 if v_scales is None else float(v_scales[l_idx])
        sm0 = rank_weights[0]["smalls"][l_idx, 0]  # type: ignore[index]
        x_in = rms_norm_ref(
            res, sm0[lay.in_norm : lay.in_norm + h_dim], geom.rms_norm_eps
        )

        attn_parts = []
        for r in range(tp):
            rw = rank_weights[r]
            sm = rw["smalls"][l_idx, 0]  # type: ignore[index]
            if not is_g:
                w_qkv = rw["qkv_s"][s_idx]  # type: ignore[index]
                w_o = rw["o_s"][s_idx]  # type: ignore[index]
                s_qkv = sm[lay.qkv_s : lay.qkv_s + geom.qkv_s_n]
                qkv = fp8_linear_ref(
                    x_in,
                    w_qkv,
                    s_qkv,
                    act_mode=act_mode,
                    high_precision=high_precision,
                )
                q = qkv[:, : geom.q_s].reshape(b_sz, geom.nh_tp, geom.head_dim_sliding)
                k = qkv[:, geom.q_s : geom.q_s + geom.kv_s].reshape(
                    b_sz, geom.nkv_s_tp, geom.head_dim_sliding
                )
                v = qkv[:, geom.q_s + geom.kv_s :].reshape(
                    b_sz, geom.nkv_s_tp, geom.head_dim_sliding
                )
                qn = sm[lay.q_norm : lay.q_norm + geom.head_dim_sliding]
                kn = sm[lay.k_norm : lay.k_norm + geom.head_dim_sliding]
                q = apply_neox_rope_ref(
                    rms_norm_ref(q, qn, geom.rms_norm_eps), cos_s, sin_s
                )
                k = apply_neox_rope_ref(
                    rms_norm_ref(k, kn, geom.rms_norm_eps), cos_s, sin_s
                )
                v = rms_norm_ref(v, None, geom.rms_norm_eps)
                ao, pools[r][p_idx] = paged_gqa_decode_ref(
                    q,
                    k,
                    v,
                    pools[r][p_idx],
                    bt,
                    seq_lens,
                    num_reqs,
                    table_scale=pool_spec.swa_table_scale,
                    sliding_window=geom.sliding_window,
                    sm_scale=geom.sm_scale,
                    k_scale=ks,
                    v_scale=vs,
                    layout=pool_spec.layout,
                    tokens_per_req=tokens_per_req,
                )
                ao_2d = ao.reshape(b_sz, geom.q_s)
            else:
                w_qkv = rw[
                    "qkv_g"
                ][
                    g_idx
                ][  # type: ignore[index]
                    :, : geom.qkv_g_active_n
                ]
                w_o = rw["o_g"][g_idx]  # type: ignore[index]
                s_qkv = sm[lay.qkv_s : lay.qkv_s + geom.qkv_g_active_n]
                qk = fp8_linear_ref(
                    x_in,
                    w_qkv,
                    s_qkv,
                    act_mode=act_mode,
                    high_precision=high_precision,
                )
                q = qk[:, : geom.q_g].reshape(b_sz, geom.nh_tp, geom.head_dim_global)
                k_raw = qk[:, geom.q_g : geom.q_g + geom.kv_g].reshape(
                    b_sz, geom.nkv_g_tp, geom.head_dim_global
                )
                v_raw = (
                    k_raw
                    if geom.attention_k_eq_v
                    else qk[:, geom.q_g + geom.kv_g :].reshape(
                        b_sz, geom.nkv_g_tp, geom.head_dim_global
                    )
                )
                qn = sm[lay.q_norm : lay.q_norm + geom.head_dim_global]
                kn = sm[lay.k_norm : lay.k_norm + geom.head_dim_global]
                q = apply_neox_rope_ref(
                    rms_norm_ref(q, qn, geom.rms_norm_eps), cos_g, sin_g
                )
                k = apply_neox_rope_ref(
                    rms_norm_ref(k_raw, kn, geom.rms_norm_eps), cos_g, sin_g
                )
                v = rms_norm_ref(v_raw, None, geom.rms_norm_eps)
                ao, pools[r][p_idx] = paged_gqa_decode_ref(
                    q,
                    k,
                    v,
                    pools[r][p_idx],
                    bt,
                    seq_lens,
                    num_reqs,
                    table_scale=pool_spec.global_table_scale,
                    sliding_window=None,
                    sm_scale=geom.sm_scale,
                    k_scale=ks,
                    v_scale=vs,
                    layout=pool_spec.layout,
                    tokens_per_req=tokens_per_req,
                )
                ao_2d = ao.reshape(b_sz, geom.q_g)
            s_o = sm[lay.o_s : lay.o_s + h_dim]
            attn_parts.append(
                fp8_linear_ref(
                    ao_2d,
                    w_o,
                    s_o,
                    act_mode=act_mode,
                    high_precision=high_precision,
                )
            )
        if is_g:
            g_idx += 1
        else:
            s_idx += 1

        a_sum = sum(p.astype(F32) for p in attn_parts).astype(BF16)
        a_norm = rms_norm_ref(
            a_sum,
            sm0[lay.post_attn_norm : lay.post_attn_norm + h_dim],
            geom.rms_norm_eps,
        )
        res = (a_norm + res).astype(BF16)

        x_ff = rms_norm_ref(
            res,
            sm0[lay.pre_ff_norm : lay.pre_ff_norm + h_dim],
            geom.rms_norm_eps,
        )
        mlp_parts = []
        for r in range(tp):
            rw = rank_weights[r]
            sm = rw["smalls"][l_idx, 0]  # type: ignore[index]
            w_gu = rw["gu"][l_idx]  # type: ignore[index]
            w_dn = rw["dn"][l_idx]  # type: ignore[index]
            s_gu = sm[lay.gu_s : lay.gu_s + 2 * geom.inter_tp]
            s_dn = sm[lay.dn_s : lay.dn_s + h_dim]
            gu = fp8_linear_ref(
                x_ff,
                w_gu,
                s_gu,
                act_mode=act_mode,
                high_precision=high_precision,
            )
            mid = gelu_tanh_and_mul_ref(gu[:, : geom.inter_tp], gu[:, geom.inter_tp :])
            mlp_parts.append(
                fp8_linear_ref(
                    mid,
                    w_dn,
                    s_dn,
                    act_mode=act_mode,
                    high_precision=high_precision,
                )
            )
        m_sum = sum(p.astype(F32) for p in mlp_parts).astype(BF16)
        m_norm = rms_norm_ref(
            m_sum,
            sm0[lay.post_ff_norm : lay.post_ff_norm + h_dim],
            geom.rms_norm_eps,
        )
        l_scalar = sm0[lay.scalars].astype(BF16)
        res = ((m_norm + res).astype(BF16) * l_scalar).astype(BF16)

    fn = rank_weights[0]["final_norm"][0]  # type: ignore[index]
    return rms_norm_ref(res, fn, geom.rms_norm_eps), pools
