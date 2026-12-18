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
"""Fused Pallas kernels for the Qwen3-VL vision encoder block on TPU v6e.

Targets the Qwen3-VL vision block (`hidden=1152, num_heads=16, head_dim=72,
intermediate_size=4304, hidden_act="gelu_pytorch_tanh"`, replicated, bf16)
and replaces each block forward with two eager Pallas custom ops. Weights are
repacked in place at load time, so no extra weight copies live in HBM:

1. `pallas::v6e_vision_fused_attn_block` (`x + attn(norm1(x))`):
   - `_vision_ln1_qkv_rope_hm_128`: LayerNorm + QKV projection (two groups of
     8 heads, weights resident in VMEM) + RoPE, emitting 128-lane head-major
     `(n_frames, 16, valid_len, 128)` `q_t, k_t, v_aug_t`, with V augmented by
     a ones column (`lane 72 == 1.0`).
   - `_per_frame_2head_nk{1,2}_v6e`: per-frame flash attention on those tiles.
   - `_vision_hm_proj_res_128`: head-major concat + `proj` + residual add
     (trailing padded rows get `x_res + b_proj`).
   - A runtime `cu_seqlens` uniformity check (`lax.cond`) falls back to plain
     LayerNorm + QKV + RoPE + `sparse_segment_flash_attention_v6e` + proj +
     residual for warmup or ragged batches, rebuilding `w_qkv` and `w_proj`
     from the packed weights.

2. `pallas::v6e_vision_fused_mlp_block` (`x + mlp(norm2(x))`):
   - `_vision_ln2_mlp_res_v6e`: LayerNorm + `fc1` (`1152 -> 4304`, split
     `2048 + 2256`) + tanh-GELU (via `exp2` sigmoid) + `fc2` + residual add,
     without writing the `(seq_len, 4304)` intermediate to HBM.

Manual `pltpu.make_async_copy` transfers use full 128-lane `(rows, 128)` or
`(rows, 1152)` tiles with `rows % 8 == 0` and `pl.multiple_of` hints so every
DMA is at least 2048 bytes and 512-byte aligned.
"""

from typing import Any

import torch
from torch import nn

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.flash_attention.v6e_vision_flash_kernel import (
    DEFAULT_VMEM_LIMIT_BYTES,
    LOG2E,
    NUM_LANES,
    NUM_SUBLANES,
    _per_frame_2head_nk1_v6e,
    _per_frame_2head_nk2_v6e,
    sparse_segment_flash_attention_v6e,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_SQRT_2_OVER_PI = 0.7978845608028654
_NEG_2_LOG2E_SQRT_2_OVER_PI = -2.0 * LOG2E * _SQRT_2_OVER_PI
_VIT_HIDDEN = 1152
_VIT_HEADS = 16
_VIT_HEAD_DIM = 72
_VIT_INTER = 4304
_VIT_EPS = 1e-6

_FUSED_ATTN_OP: Any = None
_FUSED_MLP_OP: Any = None
_SP_LOCAL_MERGE_OP: Any = None
_ORIG_VISION_BLOCK_FORWARD: Any = None


def _layernorm_jax(x, g, b, eps: float = _VIT_EPS):
    import jax.numpy as jnp
    from jax import lax

    xf = x.astype(jnp.float32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean((xf - mean) ** 2, axis=-1, keepdims=True)
    y = (xf - mean) * lax.rsqrt(var + eps) * g.astype(jnp.float32) + b.astype(
        jnp.float32
    )
    return y.astype(x.dtype)


def _apply_vision_rope_jax(t, cos_36, sin_36):
    import jax.numpy as jnp

    cos = jnp.concatenate([cos_36, cos_36], axis=-1).astype(jnp.float32)[:, None, :]
    sin = jnp.concatenate([sin_36, sin_36], axis=-1).astype(jnp.float32)[:, None, :]
    t1, t2 = t[..., :36], t[..., 36:]
    rot = jnp.concatenate([-t2, t1], axis=-1)
    return (t.astype(jnp.float32) * cos + rot.astype(jnp.float32) * sin).astype(t.dtype)


def _vision_ln1_qkv_rope_hm_128(
    x,
    ln1_g,
    ln1_b,
    w_qkv_g8,
    b_qkv_g8,
    rot8_128,
    cos_36,
    sin_36,
    *,
    n_frames: int,
    valid_len: int,
    eps: float = _VIT_EPS,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
):
    """LayerNorm + QKV + RoPE, emitting 128-lane head-major q/k/v tiles.

    Q/K channels are permuted per head (two groups of 8 heads) so 64 of the 72
    head dims get RoPE with plain VPU ops; only the last 8 dims per head need
    one 128x128 block-diagonal swap matmul per group. cos/sin are fused into
    one ``cossin_128`` input, and the output DMAs of 8 heads are pipelined
    across groups and row tiles (``obuf (2, 8, 3, bm, 128)``). Q and K share
    the same channel permutation, so ``Q @ K^T`` is unchanged; V stays in
    canonical order with ``lane 72 == 1.0``.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    hidden = _VIT_HIDDEN
    num_heads = _VIT_HEADS
    bm = 1152
    nt = (valid_len + bm - 1) // bm
    rem = valid_len - (nt - 1) * bm
    any_space = (
        getattr(pl, "ANY", None)
        or getattr(pltpu, "ANY", None)
        or pltpu.TPUMemorySpace.ANY
    )

    ln1_g8 = jnp.broadcast_to(
        ln1_g.astype(jnp.float32)[None, :], (NUM_SUBLANES, hidden)
    )
    ln1_b8 = jnp.broadcast_to(
        ln1_b.astype(jnp.float32)[None, :], (NUM_SUBLANES, hidden)
    )
    b_g8_col = jnp.broadcast_to(
        b_qkv_g8.astype(jnp.bfloat16)[:, :, None], (2, 1728, NUM_LANES)
    )

    # cossin_128: [seq_len, 128] f32; identical for every layer, so XLA CSE
    # computes it once per forward.
    c36_f = cos_36.astype(jnp.float32)
    s36_f = sin_36.astype(jnp.float32)
    z24 = jnp.zeros((x.shape[0], 24), dtype=jnp.float32)
    cossin_128 = jnp.concatenate(
        [
            c36_f[:, 0:32],
            c36_f[:, 32:36],
            c36_f[:, 32:36],
            z24,
            s36_f[:, 0:32],
            -s36_f[:, 32:36],
            s36_f[:, 32:36],
            z24,
        ],
        axis=-1,
    )

    def _align8(val):
        return val if isinstance(val, int) else pl.multiple_of(val, NUM_SUBLANES)

    def _kernel(
        x_hbm,
        g_hbm,
        b_ln_hbm,
        w_hbm,
        b_hbm,
        rot8_hbm,
        cs_hbm,
        q_hbm,
        k_hbm,
        v_hbm,
        gbuf,
        b_ln_buf,
        wbuf,
        bbuf,
        rot8_buf,
        xbuf,
        csbuf,
        obuf,
        sem,
    ):
        f = pl.program_id(0)
        ti = pl.program_id(1)
        lin = f * nt + ti
        total = pl.num_programs(0) * nt
        any_next = (lin + 1) < total
        xslot = lin & 1
        nxslot = 1 - xslot

        nti = ti + 1
        carry = nti == nt
        nti_s = jnp.where(carry, 0, nti)
        nf_s = jnp.where(carry, f + 1, f)

        prev_lin = lin - 1
        pf = prev_lin // nt
        pti = prev_lin - pf * nt

        def _run_x_copies(ff, ii, xs, is_wait: bool):
            def _do(sz: int):
                row_off = _align8(ff * valid_len + ii * bm)
                cs = (
                    pltpu.make_async_copy(
                        x_hbm.at[pl.ds(row_off, sz), :],
                        xbuf.at[xs, pl.ds(0, sz), :],
                        sem.at[1, xs],
                    ),
                    pltpu.make_async_copy(
                        cs_hbm.at[pl.ds(row_off, sz), :],
                        csbuf.at[xs, pl.ds(0, sz), :],
                        sem.at[1, xs],
                    ),
                )
                for c in cs:
                    if is_wait:
                        c.wait()
                    else:
                        c.start()

            if rem == bm:
                _do(bm)
            else:

                @pl.when(ii < nt - 1)
                def _full():
                    _do(bm)

                @pl.when(ii == nt - 1)
                def _tail():
                    _do(rem)

        def _run_group_o_copies(ff, grp: int, ii, is_wait: bool):
            def _do(sz: int):
                tile_off = _align8(ii * bm)
                h_base = grp * 8
                for lh in range(8):
                    hh = h_base + lh
                    cq = pltpu.make_async_copy(
                        obuf.at[grp, lh, 0, pl.ds(0, sz), :],
                        q_hbm.at[ff, hh, pl.ds(tile_off, sz), :],
                        sem.at[2, grp],
                    )
                    ck = pltpu.make_async_copy(
                        obuf.at[grp, lh, 1, pl.ds(0, sz), :],
                        k_hbm.at[ff, hh, pl.ds(tile_off, sz), :],
                        sem.at[2, grp],
                    )
                    cv = pltpu.make_async_copy(
                        obuf.at[grp, lh, 2, pl.ds(0, sz), :],
                        v_hbm.at[ff, hh, pl.ds(tile_off, sz), :],
                        sem.at[2, grp],
                    )
                    if is_wait:
                        cq.wait()
                        ck.wait()
                        cv.wait()
                    else:
                        cq.start()
                        ck.start()
                        cv.start()

            if rem == bm:
                _do(bm)
            else:

                @pl.when(ii < nt - 1)
                def _full():
                    _do(bm)

                @pl.when(ii == nt - 1)
                def _tail():
                    _do(rem)

        @pl.when(lin == 0)
        def _init_w():
            cg = pltpu.make_async_copy(g_hbm, gbuf, sem.at[0, 0])
            cbln = pltpu.make_async_copy(b_ln_hbm, b_ln_buf, sem.at[0, 0])
            cw = pltpu.make_async_copy(w_hbm, wbuf, sem.at[0, 0])
            cb = pltpu.make_async_copy(b_hbm, bbuf, sem.at[0, 0])
            cr = pltpu.make_async_copy(rot8_hbm, rot8_buf, sem.at[0, 0])
            cg.start()
            cbln.start()
            cw.start()
            cb.start()
            cr.start()
            _run_x_copies(0, 0, 0, False)
            cg.wait()
            cbln.wait()
            cw.wait()
            cb.wait()
            cr.wait()

        _run_x_copies(f, ti, xslot, True)

        @pl.when(any_next)
        def _pref_x():
            _run_x_copies(nf_s, nti_s, nxslot, False)

        xf = xbuf[xslot].astype(jnp.float32)
        mean = jnp.sum(xf, axis=1, keepdims=True) * (1.0 / float(hidden))
        diff = xf - mean
        var = jnp.sum(diff * diff, axis=1, keepdims=True) * (1.0 / float(hidden))
        rstd = lax.rsqrt(var + eps)
        g_row = jnp.tile(gbuf[...], (bm // NUM_SUBLANES, 1))
        b_ln_row = jnp.tile(b_ln_buf[...], (bm // NUM_SUBLANES, 1))
        x_t = jnp.transpose((diff * rstd * g_row + b_ln_row).astype(jnp.bfloat16))

        cs_t = jnp.transpose(csbuf[xslot])
        c32 = jnp.tile(cs_t[0:32, :], (8, 1))
        s32 = jnp.tile(cs_t[64:96, :], (8, 1))
        c8 = jnp.tile(cs_t[32:40, :], (16, 1))
        s8 = jnp.tile(cs_t[96:104, :], (16, 1))
        rot8_m = rot8_buf[...]
        z56 = jnp.zeros((NUM_LANES - _VIT_HEAD_DIM, bm), dtype=jnp.bfloat16)
        v_pad = (
            lax.broadcasted_iota(jnp.int32, (NUM_LANES - _VIT_HEAD_DIM, bm), 0) == 0
        ).astype(jnp.bfloat16)

        for g in range(2):
            b_col = jnp.tile(bbuf[g], (1, bm // NUM_LANES)).astype(jnp.float32)
            y = jnp.dot(wbuf[g], x_t, preferred_element_type=jnp.float32) + b_col

            q_lo = y[0:256, :]
            q_hi = y[256:512, :]
            q_lo_r = (q_lo * c32 - q_hi * s32).astype(jnp.bfloat16)
            q_hi_r = (q_hi * c32 + q_lo * s32).astype(jnp.bfloat16)

            k_lo = y[576:832, :]
            k_hi = y[832:1088, :]
            k_lo_r = (k_lo * c32 - k_hi * s32).astype(jnp.bfloat16)
            k_hi_r = (k_hi * c32 + k_lo * s32).astype(jnp.bfloat16)

            qk_l8 = jnp.concatenate([y[512:576, :], y[1088:1152, :]], axis=0)
            qk_l8_sw = jnp.dot(
                rot8_m, qk_l8.astype(jnp.bfloat16), preferred_element_type=jnp.float32
            )
            qk_l8_r = (qk_l8 * c8 + qk_l8_sw * s8).astype(jnp.bfloat16)

            @pl.when(lin >= 1)
            def _wait_prev_g(grp=g):
                _run_group_o_copies(pf, grp, pti, True)

            for lh in range(8):
                q_h = jnp.concatenate(
                    [
                        q_lo_r[lh * 32 : (lh + 1) * 32, :],
                        q_hi_r[lh * 32 : (lh + 1) * 32, :],
                        qk_l8_r[lh * 8 : (lh + 1) * 8, :],
                        z56,
                    ],
                    axis=0,
                )
                k_h = jnp.concatenate(
                    [
                        k_lo_r[lh * 32 : (lh + 1) * 32, :],
                        k_hi_r[lh * 32 : (lh + 1) * 32, :],
                        qk_l8_r[64 + lh * 8 : 64 + (lh + 1) * 8, :],
                        z56,
                    ],
                    axis=0,
                )
                v_h = jnp.concatenate(
                    [
                        y[1152 + lh * 72 : 1152 + (lh + 1) * 72, :].astype(
                            jnp.bfloat16
                        ),
                        v_pad,
                    ],
                    axis=0,
                )
                obuf[g, lh, 0] = jnp.transpose(q_h)
                obuf[g, lh, 1] = jnp.transpose(k_h)
                obuf[g, lh, 2] = jnp.transpose(v_h)

            _run_group_o_copies(f, g, ti, False)

        @pl.when(lin == total - 1)
        def _drain_last():
            _run_group_o_copies(f, 0, ti, True)
            _run_group_o_copies(f, 1, ti, True)

    out_struct = jax.ShapeDtypeStruct(
        (n_frames, num_heads, valid_len, NUM_LANES), jnp.bfloat16
    )
    return pl.pallas_call(
        _kernel,
        out_shape=(out_struct, out_struct, out_struct),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(n_frames, nt),
            in_specs=[pl.BlockSpec(memory_space=any_space)] * 7,
            out_specs=(
                pl.BlockSpec(memory_space=any_space),
                pl.BlockSpec(memory_space=any_space),
                pl.BlockSpec(memory_space=any_space),
            ),
            scratch_shapes=[
                pltpu.VMEM((NUM_SUBLANES, hidden), jnp.float32),
                pltpu.VMEM((NUM_SUBLANES, hidden), jnp.float32),
                pltpu.VMEM((2, 1728, hidden), jnp.bfloat16),
                pltpu.VMEM((2, 1728, NUM_LANES), jnp.bfloat16),
                pltpu.VMEM((NUM_LANES, NUM_LANES), jnp.bfloat16),
                pltpu.VMEM((2, bm, hidden), jnp.bfloat16),
                pltpu.VMEM((2, bm, NUM_LANES), jnp.float32),
                pltpu.VMEM((2, 8, 3, bm, NUM_LANES), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((3, 2)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
    )(x, ln1_g8, ln1_b8, w_qkv_g8, b_g8_col, rot8_128, cossin_128)


def _vision_hm_proj_res_128(
    out_t,
    x_res,
    w_proj_t,
    b_proj,
    *,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
):
    """Head-major attention output -> concat + proj + residual add."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    n_frames, num_heads, valid_len, d_pad = out_t.shape
    if d_pad != NUM_LANES:
        raise ValueError(f"_vision_hm_proj_res_128 requires d_pad==128, got {d_pad}")
    seq_len, hidden = x_res.shape
    bm = 1152
    nt = (valid_len + bm - 1) // bm
    rem = valid_len - (nt - 1) * bm
    total_static = n_frames * nt
    tail_pad = seq_len - n_frames * valid_len
    any_space = (
        getattr(pl, "ANY", None)
        or getattr(pltpu, "ANY", None)
        or pltpu.TPUMemorySpace.ANY
    )

    b_proj_bf = b_proj.astype(jnp.bfloat16)
    b_proj_col = jnp.broadcast_to(b_proj_bf[:, None], (hidden, NUM_LANES))
    b_proj_row = jnp.broadcast_to(b_proj_bf[None, :], (NUM_SUBLANES, hidden))

    def _align8(val):
        return val if isinstance(val, int) else pl.multiple_of(val, NUM_SUBLANES)

    def _kernel(
        o_in_hbm,
        x_res_hbm,
        wp_hbm,
        bp_col_hbm,
        bp_row_hbm,
        y_hbm,
        wp_buf,
        bp_col_buf,
        bp_row_buf,
        hbuf,
        cat_buf,
        rbuf,
        obuf,
        tbuf,
        sem,
    ):
        f = pl.program_id(0)
        ti = pl.program_id(1)
        lin = f * nt + ti
        total = pl.num_programs(0) * nt
        any_next = (lin + 1) < total
        slot = lin & 1
        nslot = 1 - slot

        nti = ti + 1
        carry = nti == nt
        nti_s = jnp.where(carry, 0, nti)
        nf_s = jnp.where(carry, f + 1, f)

        def _run_tile_in(ff, ii, s, is_wait: bool):
            def _do(sz: int):
                row_off = _align8(ff * valid_len + ii * bm)
                tile_off = _align8(ii * bm)
                cs = [
                    pltpu.make_async_copy(
                        x_res_hbm.at[pl.ds(row_off, sz), :],
                        rbuf.at[s, pl.ds(0, sz), :],
                        sem.at[1, s],
                    )
                ]
                for h in range(num_heads):
                    cs.append(
                        pltpu.make_async_copy(
                            o_in_hbm.at[ff, h, pl.ds(tile_off, sz), :],
                            hbuf.at[s, h, pl.ds(0, sz), :],
                            sem.at[2, s],
                        )
                    )
                for c in cs:
                    if is_wait:
                        c.wait()
                    else:
                        c.start()

            if rem == bm:
                _do(bm)
            else:

                @pl.when(ii < nt - 1)
                def _full():
                    _do(bm)

                @pl.when(ii == nt - 1)
                def _tail():
                    _do(rem)

        def _run_out(ff, ii, s, is_wait: bool):
            def _do(sz: int):
                row_off = _align8(ff * valid_len + ii * bm)
                c = pltpu.make_async_copy(
                    obuf.at[s, pl.ds(0, sz), :],
                    y_hbm.at[pl.ds(row_off, sz), :],
                    sem.at[3, s],
                )
                if is_wait:
                    c.wait()
                else:
                    c.start()

            if rem == bm:
                _do(bm)
            else:

                @pl.when(ii < nt - 1)
                def _full():
                    _do(bm)

                @pl.when(ii == nt - 1)
                def _tail():
                    _do(rem)

        @pl.when(lin == 0)
        def _init():
            cw = pltpu.make_async_copy(wp_hbm, wp_buf, sem.at[0, 0])
            cbc = pltpu.make_async_copy(bp_col_hbm, bp_col_buf, sem.at[0, 0])
            cbr = pltpu.make_async_copy(bp_row_hbm, bp_row_buf, sem.at[0, 0])
            cw.start()
            cbc.start()
            cbr.start()
            _run_tile_in(0, 0, 0, False)
            cw.wait()
            cbc.wait()
            cbr.wait()

        _run_tile_in(f, ti, slot, True)

        @pl.when(any_next)
        def _pref_next():
            _run_tile_in(nf_s, nti_s, nslot, False)

        for h in range(num_heads):
            cat_buf[h * _VIT_HEAD_DIM : (h + 1) * _VIT_HEAD_DIM, :] = jnp.transpose(
                hbuf[slot, h]
            )[:_VIT_HEAD_DIM, :]

        b_col = jnp.tile(bp_col_buf[...], (1, bm // NUM_LANES)).astype(jnp.float32)
        y_t = (
            jnp.dot(wp_buf[...], cat_buf[...], preferred_element_type=jnp.float32)
            + b_col
        )
        proj_bf = jnp.transpose(y_t.astype(jnp.bfloat16))
        y_tile = (proj_bf + rbuf[slot]).astype(jnp.bfloat16)

        @pl.when(lin >= 2)
        def _wait_prev_o():
            pl_lin = lin - 2
            pf = pl_lin // nt
            pti = pl_lin - pf * nt
            _run_out(pf, pti, slot, True)

        obuf[slot] = y_tile
        _run_out(f, ti, slot, False)

        @pl.when(lin == total - 1)
        def _epilogue():
            if total_static >= 2:
                p1 = total - 2
                _run_out(p1 // nt, p1 - (p1 // nt) * nt, p1 & 1, True)
            _run_out(f, ti, slot, True)
            if tail_pad > 0:
                cr_t = pltpu.make_async_copy(
                    x_res_hbm.at[pl.ds(n_frames * valid_len, tail_pad), :],
                    tbuf,
                    sem.at[0, 1],
                )
                cr_t.start()
                cr_t.wait()
                b_row = jnp.tile(bp_row_buf[...], (tail_pad // NUM_SUBLANES, 1))
                tbuf[...] = (tbuf[...] + b_row).astype(jnp.bfloat16)
                cw_t = pltpu.make_async_copy(
                    tbuf,
                    y_hbm.at[pl.ds(n_frames * valid_len, tail_pad), :],
                    sem.at[0, 1],
                )
                cw_t.start()
                cw_t.wait()

    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((seq_len, hidden), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(n_frames, nt),
            in_specs=[pl.BlockSpec(memory_space=any_space)] * 5,
            out_specs=pl.BlockSpec(memory_space=any_space),
            scratch_shapes=[
                pltpu.VMEM((hidden, hidden), jnp.bfloat16),
                pltpu.VMEM((hidden, NUM_LANES), jnp.bfloat16),
                pltpu.VMEM((NUM_SUBLANES, hidden), jnp.bfloat16),
                pltpu.VMEM((2, num_heads, bm, NUM_LANES), jnp.bfloat16),
                pltpu.VMEM((hidden, bm), jnp.bfloat16),
                pltpu.VMEM((2, bm, hidden), jnp.bfloat16),
                pltpu.VMEM((2, bm, hidden), jnp.bfloat16),
                pltpu.VMEM((max(tail_pad, NUM_SUBLANES), hidden), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((4, 2)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
    )(out_t, x_res, w_proj_t, b_proj_col, b_proj_row)


def vision_fused_attn_block_v6e(
    x: torch.Tensor,
    ln1_g: torch.Tensor,
    ln1_b: torch.Tensor,
    w_qkv_g8: torch.Tensor,
    b_qkv: torch.Tensor,
    rot_mat_128: torch.Tensor,
    w_proj_t: torch.Tensor,
    b_proj: torch.Tensor,
    cos_36: torch.Tensor,
    sin_36: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    eps: float = _VIT_EPS,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
) -> torch.Tensor:
    """Full fused ViT attention block `x + attn(norm1(x))` with runtime fallback."""
    import jax.numpy as jnp
    from jax import lax

    seq_len, hidden = x.shape
    scale_log2e = float((_VIT_HEAD_DIM**-0.5) * LOG2E)
    cu = cu_seqlens.astype(jnp.int32)

    def _fallback(args):
        xf, g1, b1, wqkv_g8, bqkv_g8, wproj_t, bproj, c36, s36, cuf = args
        # Undo the QKV packing done by `maybe_install` (no extra weight copy).
        q_lo = wqkv_g8[:, 0:256, :].reshape(_VIT_HEADS, 32, hidden)
        q_hi = wqkv_g8[:, 256:512, :].reshape(_VIT_HEADS, 32, hidden)
        q_l8 = wqkv_g8[:, 512:576, :].reshape(_VIT_HEADS, 8, hidden)
        wq = jnp.concatenate([q_lo, q_l8[:, 0:4, :], q_hi, q_l8[:, 4:8, :]], axis=1)
        k_lo = wqkv_g8[:, 576:832, :].reshape(_VIT_HEADS, 32, hidden)
        k_hi = wqkv_g8[:, 832:1088, :].reshape(_VIT_HEADS, 32, hidden)
        k_l8 = wqkv_g8[:, 1088:1152, :].reshape(_VIT_HEADS, 8, hidden)
        wk = jnp.concatenate([k_lo, k_l8[:, 0:4, :], k_hi, k_l8[:, 4:8, :]], axis=1)
        wv = wqkv_g8[:, 1152:1728, :].reshape(_VIT_HEADS, _VIT_HEAD_DIM, hidden)
        w_qkv = jnp.transpose(jnp.stack([wq, wk, wv], axis=1), (3, 1, 0, 2)).reshape(
            hidden, 3 * hidden
        )
        bq_lo = bqkv_g8[:, 0:256].reshape(_VIT_HEADS, 32)
        bq_hi = bqkv_g8[:, 256:512].reshape(_VIT_HEADS, 32)
        bq_l8 = bqkv_g8[:, 512:576].reshape(_VIT_HEADS, 8)
        bq = jnp.concatenate([bq_lo, bq_l8[:, 0:4], bq_hi, bq_l8[:, 4:8]], axis=1)
        bk_lo = bqkv_g8[:, 576:832].reshape(_VIT_HEADS, 32)
        bk_hi = bqkv_g8[:, 832:1088].reshape(_VIT_HEADS, 32)
        bk_l8 = bqkv_g8[:, 1088:1152].reshape(_VIT_HEADS, 8)
        bk = jnp.concatenate([bk_lo, bk_l8[:, 0:4], bk_hi, bk_l8[:, 4:8]], axis=1)
        bv = bqkv_g8[:, 1152:1728].reshape(_VIT_HEADS, _VIT_HEAD_DIM)
        bqkv = jnp.transpose(jnp.stack([bq, bk, bv], axis=1), (1, 0, 2)).reshape(
            3 * hidden
        )
        w_proj = jnp.transpose(wproj_t, (1, 0))
        xn = _layernorm_jax(xf, g1, b1, eps=eps)
        qkv = (
            jnp.dot(xn, w_qkv, preferred_element_type=jnp.float32)
            + bqkv.astype(jnp.float32)
        ).astype(xf.dtype)
        q, k, v = jnp.split(
            qkv.reshape(seq_len, 3, _VIT_HEADS, _VIT_HEAD_DIM), 3, axis=1
        )
        q = _apply_vision_rope_jax(q[:, 0], c36, s36)
        k = _apply_vision_rope_jax(k[:, 0], c36, s36)
        v = v[:, 0]

        pad = (-seq_len) % 1024
        padded = seq_len + pad

        def _prep(t):
            t = t[None, ...]
            if pad:
                t = jnp.pad(t, ((0, 0), (0, pad), (0, 0), (0, 0)))
            return jnp.transpose(t, (0, 2, 1, 3))

        pos = jnp.arange(padded, dtype=jnp.int32)
        seg = jnp.sum(pos[None, :] >= cuf[:, None], axis=0, dtype=jnp.int32)
        is_pad = (pos >= cuf[-1]) | (pos >= seq_len)
        q_seg = jnp.where(is_pad, -1, seg)[None, :]
        kv_seg = jnp.where(is_pad, -2, seg)[None, :]
        q_scaled = (q.astype(jnp.float32) * jnp.float32(scale_log2e)).astype(q.dtype)
        out = sparse_segment_flash_attention_v6e(
            _prep(q_scaled),
            _prep(k),
            _prep(v),
            q_seg,
            kv_seg,
            sm_scale=1.0,
            q_prescaled_log2e=True,
            vmem_limit_bytes=vmem_limit_bytes,
            block_q=1024,
            block_k=1024,
        )
        out_2d = jnp.transpose(out, (0, 2, 1, 3))[0, :seq_len].reshape(seq_len, hidden)
        proj = (
            jnp.dot(out_2d, w_proj, preferred_element_type=jnp.float32)
            + bproj.astype(jnp.float32)
        ).astype(xf.dtype)
        return (xf + proj).astype(xf.dtype)

    fast_spec = None
    if x.dtype == jnp.bfloat16 and hidden == _VIT_HIDDEN:
        if seq_len in (11200, 11264):
            fast_spec = ("nk2", 2, 5600, 1400, 2816)
        elif seq_len in (22400, 22528):
            fast_spec = ("nk2", 4, 5600, 1400, 2816)
        elif seq_len == 9216:
            fast_spec = ("nk1", 4, 2304, 1152, 2304)
        elif seq_len == 7168:
            fast_spec = ("nk1", 3, 2304, 1152, 2304)
        elif seq_len == 5120:
            fast_spec = ("nk1", 2, 2304, 1152, 2304)
        elif seq_len == 2304:
            fast_spec = ("nk1", 1, 2304, 1152, 2304)

    payload = (x, ln1_g, ln1_b, w_qkv_g8, b_qkv, w_proj_t, b_proj, cos_36, sin_36, cu)
    if fast_spec is None or cu.shape[0] < fast_spec[1] + 1:
        return _fallback(payload)

    mode, n_frames, frame_len, bq, bk = fast_spec
    total_valid = n_frames * frame_len
    expected = jnp.arange(n_frames + 1, dtype=jnp.int32) * jnp.int32(frame_len)
    pad_cu = cu.shape[0] - (n_frames + 1)
    if pad_cu > 0:
        expected = jnp.concatenate(
            [expected, jnp.full((pad_cu,), total_valid, dtype=jnp.int32)]
        )
    is_uniform = jnp.all(cu == expected)

    def _fast(args):
        xf, g1, b1, wqkv_g8, bqkv, wproj_t, bproj, c36, s36, _ = args
        q_t, k_t, v_aug_t = _vision_ln1_qkv_rope_hm_128(
            xf,
            g1,
            b1,
            wqkv_g8,
            bqkv,
            rot_mat_128,
            c36,
            s36,
            n_frames=n_frames,
            valid_len=frame_len,
            eps=eps,
            vmem_limit_bytes=vmem_limit_bytes,
        )
        if mode == "nk2":
            out_t = _per_frame_2head_nk2_v6e(
                q_t,
                k_t,
                v_aug_t,
                sm_scale_log2e=scale_log2e,
                head_dim=_VIT_HEAD_DIM,
                bq=bq,
                bk=bk,
                vmem_limit_bytes=vmem_limit_bytes,
            )
        else:
            out_t = _per_frame_2head_nk1_v6e(
                q_t,
                k_t,
                v_aug_t,
                sm_scale_log2e=scale_log2e,
                head_dim=_VIT_HEAD_DIM,
                bq=bq,
                vmem_limit_bytes=vmem_limit_bytes,
            )
        return _vision_hm_proj_res_128(
            out_t,
            xf,
            wproj_t,
            bproj,
            vmem_limit_bytes=vmem_limit_bytes,
        )

    return lax.cond(is_uniform, _fast, _fallback, payload)


def _vision_ln2_mlp_res_v6e(
    x,
    ln2_g,
    ln2_b,
    w_fc1_t,
    b_fc1,
    w_fc2_t,
    b_fc2,
    *,
    eps: float = _VIT_EPS,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
):
    """LayerNorm + fc1 + tanh-GELU + fc2 + residual, weights resident in VMEM."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    seq_len, hidden = x.shape
    inter = w_fc1_t.shape[0]
    split_i = 2048
    if seq_len % 1024 == 0:
        bm = 1024
    elif seq_len % 1152 == 0:
        bm = 1152
    elif seq_len % 512 == 0:
        bm = 512
    else:
        bm = 256
    nt = seq_len // bm
    any_space = (
        getattr(pl, "ANY", None)
        or getattr(pltpu, "ANY", None)
        or pltpu.TPUMemorySpace.ANY
    )

    ln2_g8 = jnp.broadcast_to(
        ln2_g.astype(jnp.float32)[None, :], (NUM_SUBLANES, hidden)
    )
    ln2_b8 = jnp.broadcast_to(
        ln2_b.astype(jnp.float32)[None, :], (NUM_SUBLANES, hidden)
    )
    b_fc1_col = jnp.broadcast_to(
        b_fc1.astype(jnp.bfloat16)[:, None], (inter, NUM_LANES)
    )
    b_fc2_col = jnp.broadcast_to(
        b_fc2.astype(jnp.bfloat16)[:, None], (hidden, NUM_LANES)
    )

    def _align8(val):
        return val if isinstance(val, int) else pl.multiple_of(val, NUM_SUBLANES)

    def _kernel(
        x_hbm,
        g_hbm,
        b_ln_hbm,
        w1_hbm,
        b1_hbm,
        w2_hbm,
        b2_hbm,
        y_hbm,
        gbuf,
        b_ln_buf,
        w1buf,
        b1buf,
        w2buf,
        b2buf,
        xbuf,
        obuf,
        sem,
    ):
        ti = pl.program_id(0)
        slot = ti & 1
        nslot = 1 - slot

        def _x_copy(ii, s):
            off = _align8(ii * bm)
            return pltpu.make_async_copy(
                x_hbm.at[pl.ds(off, bm), :], xbuf.at[s], sem.at[1, s]
            )

        def _o_copy(ii, s):
            off = _align8(ii * bm)
            return pltpu.make_async_copy(
                obuf.at[s], y_hbm.at[pl.ds(off, bm), :], sem.at[2, s]
            )

        @pl.when(ti == 0)
        def _init_w():
            cg = pltpu.make_async_copy(g_hbm, gbuf, sem.at[0, 0])
            cbln = pltpu.make_async_copy(b_ln_hbm, b_ln_buf, sem.at[0, 0])
            cw1 = pltpu.make_async_copy(w1_hbm, w1buf, sem.at[0, 0])
            cb1 = pltpu.make_async_copy(b1_hbm, b1buf, sem.at[0, 0])
            cw2 = pltpu.make_async_copy(w2_hbm, w2buf, sem.at[0, 0])
            cb2 = pltpu.make_async_copy(b2_hbm, b2buf, sem.at[0, 0])
            cg.start()
            cbln.start()
            cw1.start()
            cb1.start()
            cw2.start()
            cb2.start()
            _x_copy(0, 0).start()
            cg.wait()
            cbln.wait()
            cw1.wait()
            cb1.wait()
            cw2.wait()
            cb2.wait()

        _x_copy(ti, slot).wait()

        @pl.when(ti + 1 < nt)
        def _pref_x():
            _x_copy(ti + 1, nslot).start()

        x_in = xbuf[slot]
        xf = x_in.astype(jnp.float32)
        mean = jnp.sum(xf, axis=1, keepdims=True) * (1.0 / float(hidden))
        diff = xf - mean
        var = jnp.sum(diff * diff, axis=1, keepdims=True) * (1.0 / float(hidden))
        rstd = lax.rsqrt(var + eps)
        g_row = jnp.tile(gbuf[...], (bm // NUM_SUBLANES, 1))
        b_ln_row = jnp.tile(b_ln_buf[...], (bm // NUM_SUBLANES, 1))
        x_t = jnp.transpose((diff * rstd * g_row + b_ln_row).astype(jnp.bfloat16))

        def _gelu_tanh_exact_f32(h_f32):
            u2 = jnp.minimum(
                _NEG_2_LOG2E_SQRT_2_OVER_PI
                * (h_f32 + 0.044715 * h_f32 * h_f32 * h_f32),
                80.0,
            )
            return (h_f32 / (1.0 + jnp.exp2(u2))).astype(jnp.bfloat16)

        b1_0 = jnp.tile(b1buf[0:split_i, :], (1, bm // NUM_LANES)).astype(jnp.float32)
        h0 = (
            (
                jnp.dot(w1buf[0:split_i, :], x_t, preferred_element_type=jnp.float32)
                + b1_0
            )
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
        g0 = _gelu_tanh_exact_f32(h0)
        acc = lax.dot_general(
            w2buf[0:split_i, :],
            g0,
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

        b1_1 = jnp.tile(b1buf[split_i:inter, :], (1, bm // NUM_LANES)).astype(
            jnp.float32
        )
        h1 = (
            (
                jnp.dot(
                    w1buf[split_i:inter, :], x_t, preferred_element_type=jnp.float32
                )
                + b1_1
            )
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
        g1 = _gelu_tanh_exact_f32(h1)
        acc = acc + lax.dot_general(
            w2buf[split_i:inter, :],
            g1,
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

        b2_col = jnp.tile(b2buf[...], (1, bm // NUM_LANES)).astype(jnp.float32)
        y_fc2 = jnp.transpose((acc + b2_col).astype(jnp.bfloat16))
        y_out = (y_fc2 + x_in).astype(jnp.bfloat16)

        @pl.when(ti >= 2)
        def _wait_prev_o():
            _o_copy(ti - 2, slot).wait()

        obuf[slot] = y_out
        _o_copy(ti, slot).start()

        @pl.when(ti == nt - 1)
        def _drain():
            if nt >= 2:
                _o_copy(nt - 2, (nt - 2) & 1).wait()
            _o_copy(nt - 1, slot).wait()

    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((seq_len, hidden), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(nt,),
            in_specs=[pl.BlockSpec(memory_space=any_space)] * 7,
            out_specs=pl.BlockSpec(memory_space=any_space),
            scratch_shapes=[
                pltpu.VMEM((NUM_SUBLANES, hidden), jnp.float32),
                pltpu.VMEM((NUM_SUBLANES, hidden), jnp.float32),
                pltpu.VMEM((inter, hidden), jnp.bfloat16),
                pltpu.VMEM((inter, NUM_LANES), jnp.bfloat16),
                pltpu.VMEM((inter, hidden), jnp.bfloat16),
                pltpu.VMEM((hidden, NUM_LANES), jnp.bfloat16),
                pltpu.VMEM((2, bm, hidden), jnp.bfloat16),
                pltpu.VMEM((2, bm, hidden), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((3, 2)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
    )(x, ln2_g8, ln2_b8, w_fc1_t, b_fc1_col, w_fc2_t, b_fc2_col)


def vision_fused_mlp_block_v6e(
    x: torch.Tensor,
    ln2_g: torch.Tensor,
    ln2_b: torch.Tensor,
    w_fc1_t: torch.Tensor,
    b_fc1: torch.Tensor,
    w_fc2_t: torch.Tensor,
    b_fc2: torch.Tensor,
    *,
    eps: float = _VIT_EPS,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
) -> torch.Tensor:
    """Full fused ViT MLP block `x + mlp(norm2(x))` with exact fallback."""
    import jax.numpy as jnp

    seq_len, hidden = x.shape
    inter = w_fc1_t.shape[0]
    if (
        x.dtype == jnp.bfloat16
        and hidden == _VIT_HIDDEN
        and inter == _VIT_INTER
        and seq_len >= 512
        and seq_len % 256 == 0
    ):
        return _vision_ln2_mlp_res_v6e(
            x,
            ln2_g,
            ln2_b,
            w_fc1_t,
            b_fc1,
            w_fc2_t,
            b_fc2,
            eps=eps,
            vmem_limit_bytes=vmem_limit_bytes,
        )

    xn = _layernorm_jax(x, ln2_g, ln2_b, eps=eps)
    w_fc1 = jnp.transpose(w_fc1_t, (1, 0))
    h = (
        jnp.dot(xn, w_fc1, preferred_element_type=jnp.float32)
        + b_fc1.astype(jnp.float32)
    ).astype(x.dtype)
    hf = h.astype(jnp.float32)
    u2 = jnp.minimum(
        _NEG_2_LOG2E_SQRT_2_OVER_PI * (hf + 0.044715 * hf * hf * hf),
        80.0,
    )
    h = (hf / (1.0 + jnp.exp2(u2))).astype(x.dtype)
    y = (
        jnp.dot(h, w_fc2_t, preferred_element_type=jnp.float32)
        + b_fc2.astype(jnp.float32)
    ).astype(x.dtype)
    return (x + y).astype(x.dtype)


def _sp_local_mm_text_merge_4tuple_v6e(
    window: torch.Tensor,
    compact_text: torch.Tensor,
    own_local_idx: torch.Tensor,
    own_text_idx: torch.Tensor,
    own_mask: torch.Tensor,
    *,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One-pass merge of vision window rows and text rows into 4 outputs.

    Emits ``(own_embeds, ds0, ds1, ds2)`` for the TPU_VIT_SP_LOCAL_HALO path,
    replacing the random gather ``window[own_local_idx]`` + ``torch.split`` +
    4x ``torch.where`` + ``zeros_like``. Each 128-row output tile reads one
    contiguous 8-aligned ``w_chunk``-row slice of ``window`` with full 128-lane
    DMAs.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    w_rows, _ = window.shape
    k_txt, vdim = compact_text.shape
    n_slabs = 4
    m_sp = own_local_idx.shape[0]
    bm = 128
    nt = m_sp // bm
    w_chunk = 136
    w_pad = 256
    any_space = (
        getattr(pl, "ANY", None)
        or getattr(pltpu, "ANY", None)
        or pltpu.TPUMemorySpace.ANY
    )

    idx_2d = own_local_idx.astype(jnp.int32).reshape(nt, bm)
    own_mask_b = own_mask != 0
    msk_2d = own_mask_b.reshape(nt, bm)
    i_min = jnp.where(msk_2d, idx_2d, jnp.int32(w_rows)).min(axis=1)
    has_mm = msk_2d.any(axis=1)
    has_txt = (~msk_2d).any(axis=1).astype(jnp.int32)
    base_raw = jnp.where(has_mm, (i_min // NUM_SUBLANES) * NUM_SUBLANES, jnp.int32(0))
    tile_base = jnp.minimum(base_raw, jnp.int32(w_rows - w_chunk)).astype(jnp.int32)

    rel_idx = jnp.where(msk_2d, idx_2d - tile_base[:, None], jnp.int32(-1)).reshape(
        m_sp
    )
    txt_idx = jnp.where(own_mask_b, jnp.int32(-1), own_text_idx.astype(jnp.int32))
    rel_idx_b = lax.broadcast_in_dim(rel_idx, (m_sp, NUM_LANES), (0,))
    txt_idx_b = lax.broadcast_in_dim(txt_idx, (m_sp, NUM_LANES), (0,))

    def _align8(val):
        return val if isinstance(val, int) else pl.multiple_of(val, NUM_SUBLANES)

    def _align128(val):
        return val if isinstance(val, int) else pl.multiple_of(val, NUM_LANES)

    def _kernel(
        base_smem,
        has_txt_smem,
        rel_ref,
        txt_ref,
        win_hbm,
        text_hbm,
        out0_hbm,
        out1_hbm,
        out2_hbm,
        out3_hbm,
        tbuf,
        wbuf,
        obuf,
        sem,
    ):
        ti = pl.program_id(0)
        c = pl.program_id(1)
        lin = ti * n_slabs + c
        total = nt * n_slabs
        any_next = (lin + 1) < total
        slot = lin & 1
        nslot = 1 - slot

        nc = c + 1
        carry = nc == n_slabs
        nc_s = jnp.where(carry, 0, nc)
        nti_s = jnp.where(carry, ti + 1, ti)

        def _win_copy(tt, cc, s):
            b0 = _align8(base_smem[tt])
            col0 = _align128(cc * vdim)
            return pltpu.make_async_copy(
                win_hbm.at[pl.ds(b0, w_chunk), pl.ds(col0, vdim)],
                wbuf.at[s, pl.ds(0, w_chunk), :],
                sem.at[1, s],
            )

        def _run_out_copy(tt, cc, s, is_wait: bool):
            r0 = _align8(tt * bm)
            out_refs = (out0_hbm, out1_hbm, out2_hbm, out3_hbm)
            for k in range(4):

                @pl.when(cc == k)
                def _do_k(k_ref=out_refs[k]):
                    cp = pltpu.make_async_copy(
                        obuf.at[s],
                        k_ref.at[pl.ds(r0, bm), :],
                        sem.at[2, s],
                    )
                    if is_wait:
                        cp.wait()
                    else:
                        cp.start()

        @pl.when(lin == 0)
        def _init():
            wbuf[:, w_chunk:w_pad, :] = jnp.zeros(
                (2, w_pad - w_chunk, vdim), dtype=jnp.bfloat16
            )
            ct = pltpu.make_async_copy(text_hbm, tbuf, sem.at[0, 0])
            ct.start()
            _win_copy(0, 0, 0).start()
            ct.wait()

        _win_copy(ti, c, slot).wait()

        @pl.when(any_next)
        def _pref_w():
            _win_copy(nti_s, nc_s, nslot).start()

        r_col = rel_ref[...]
        r_256 = jnp.concatenate([r_col, r_col], axis=1)
        iota_256 = lax.broadcasted_iota(jnp.int32, (bm, w_pad), 1)
        g_mm = (r_256 == iota_256).astype(jnp.bfloat16)

        acc = jnp.dot(g_mm, wbuf[slot], preferred_element_type=jnp.float32)

        @pl.when(lin >= 2)
        def _wait_prev_o():
            pl_lin = lin - 2
            pt = pl_lin // n_slabs
            pc = pl_lin - pt * n_slabs
            _run_out_copy(pt, pc, slot, True)

        obuf[slot] = acc.astype(jnp.bfloat16)

        @pl.when((c == 0) & (has_txt_smem[ti] != 0))
        def _add_text():
            t_col = txt_ref[...]
            t_k = jnp.tile(t_col, (1, k_txt // NUM_LANES))
            iota_k = lax.broadcasted_iota(jnp.int32, (bm, k_txt), 1)
            g_txt = (t_k == iota_k).astype(jnp.bfloat16)
            obuf[slot] = (
                obuf[slot].astype(jnp.float32)
                + jnp.dot(g_txt, tbuf[...], preferred_element_type=jnp.float32)
            ).astype(jnp.bfloat16)

        _run_out_copy(ti, c, slot, False)

        @pl.when(lin == total - 1)
        def _drain():
            p1 = total - 2
            _run_out_copy(p1 // n_slabs, p1 - (p1 // n_slabs) * n_slabs, p1 & 1, True)
            _run_out_copy(ti, c, slot, True)

    out_s = jax.ShapeDtypeStruct((m_sp, vdim), jnp.bfloat16)
    return pl.pallas_call(
        _kernel,
        out_shape=(out_s, out_s, out_s, out_s),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(nt, n_slabs),
            in_specs=[
                pl.BlockSpec((bm, NUM_LANES), lambda ti, c, *_: (ti, 0)),
                pl.BlockSpec((bm, NUM_LANES), lambda ti, c, *_: (ti, 0)),
                pl.BlockSpec(memory_space=any_space),
                pl.BlockSpec(memory_space=any_space),
            ],
            out_specs=(
                pl.BlockSpec(memory_space=any_space),
                pl.BlockSpec(memory_space=any_space),
                pl.BlockSpec(memory_space=any_space),
                pl.BlockSpec(memory_space=any_space),
            ),
            scratch_shapes=[
                pltpu.VMEM((k_txt, vdim), jnp.bfloat16),
                pltpu.VMEM((2, w_pad, vdim), jnp.bfloat16),
                pltpu.VMEM((2, bm, vdim), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((3, 2)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
    )(
        tile_base,
        has_txt,
        rel_idx_b,
        txt_idx_b,
        window,
        compact_text,
    )


def _ensure_sp_merge_op_registered() -> Any:
    global _SP_LOCAL_MERGE_OP
    if _SP_LOCAL_MERGE_OP is not None:
        return _SP_LOCAL_MERGE_OP
    import functools

    from torch_tpu._internal import pallas

    op = pallas.jax_op(
        "pallas::v6e_sp_local_mm_text_merge",
        functools.partial(
            _sp_local_mm_text_merge_4tuple_v6e,
            vmem_limit_bytes=DEFAULT_VMEM_LIMIT_BYTES,
        ),
    )
    op.register_fake(
        lambda window, compact_text, own_local_idx, own_text_idx, own_mask: (
            torch.empty(
                (own_local_idx.shape[0], compact_text.shape[1]),
                dtype=window.dtype,
                device=window.device,
            ),
            torch.empty(
                (own_local_idx.shape[0], compact_text.shape[1]),
                dtype=window.dtype,
                device=window.device,
            ),
            torch.empty(
                (own_local_idx.shape[0], compact_text.shape[1]),
                dtype=window.dtype,
                device=window.device,
            ),
            torch.empty(
                (own_local_idx.shape[0], compact_text.shape[1]),
                dtype=window.dtype,
                device=window.device,
            ),
        )
    )
    _SP_LOCAL_MERGE_OP = op
    return op


def sp_local_mm_text_merge_v6e(
    window: torch.Tensor,
    compact_text: torch.Tensor,
    own_local_idx: torch.Tensor,
    own_text_idx: torch.Tensor,
    own_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the SP-local vision/text merge kernel (registered on first use)."""
    op = _ensure_sp_merge_op_registered()
    return op(
        window,
        compact_text,
        own_local_idx.to(torch.int32),
        own_text_idx.to(torch.int32),
        own_mask.to(torch.int32),
    )


def _ensure_ops_registered() -> None:
    global _FUSED_ATTN_OP, _FUSED_MLP_OP
    if _FUSED_ATTN_OP is not None and _FUSED_MLP_OP is not None:
        return
    import functools

    from torch_tpu._internal import pallas

    if _FUSED_ATTN_OP is None:
        op_attn = pallas.jax_op(
            "pallas::v6e_vision_fused_attn_block",
            functools.partial(
                vision_fused_attn_block_v6e,
                eps=_VIT_EPS,
                vmem_limit_bytes=DEFAULT_VMEM_LIMIT_BYTES,
            ),
        )
        op_attn.register_fake(lambda x, *_: torch.empty_like(x))
        _FUSED_ATTN_OP = op_attn

    if _FUSED_MLP_OP is None:
        op_mlp = pallas.jax_op(
            "pallas::v6e_vision_fused_mlp_block",
            functools.partial(
                vision_fused_mlp_block_v6e,
                eps=_VIT_EPS,
                vmem_limit_bytes=DEFAULT_VMEM_LIMIT_BYTES,
            ),
        )
        op_mlp.register_fake(lambda x, *_: torch.empty_like(x))
        _FUSED_MLP_OP = op_mlp


def _is_gelu_tanh(act_fn: Any, tower: Any) -> bool:
    if getattr(act_fn, "approximate", None) == "tanh":
        return True
    if type(act_fn).__name__ in ("GELUTanh", "NewGELU"):
        return True
    keywords = getattr(act_fn, "keywords", None)
    if isinstance(keywords, dict) and keywords.get("approximate") == "tanh":
        return True
    cfg = getattr(tower, "config", None)
    return getattr(cfg, "hidden_act", None) == "gelu_pytorch_tanh"


def _fused_vision_block_forward(
    self,
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    rotary_pos_emb_cos: torch.Tensor | None = None,
    rotary_pos_emb_sin: torch.Tensor | None = None,
    max_seqlen: torch.Tensor | None = None,
    sequence_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    if (
        getattr(self, "_v6e_fused_backbone", False)
        and x.dim() == 3
        and x.shape[1] == 1
        and x.dtype == torch.bfloat16
    ):
        x_2d = x.squeeze(1)
        cos_36 = rotary_pos_emb_cos
        sin_36 = rotary_pos_emb_sin
        if cos_36 is None or sin_36 is None:
            cos_36 = torch.ones(
                (x_2d.shape[0], 36), dtype=x_2d.dtype, device=x_2d.device
            )
            sin_36 = torch.zeros(
                (x_2d.shape[0], 36), dtype=x_2d.dtype, device=x_2d.device
            )
        if cu_seqlens is None:
            cu_dev = torch.tensor(
                [0, x_2d.shape[0]], dtype=torch.int32, device=x_2d.device
            )
        else:
            cu_dev = cu_seqlens.to(device=x_2d.device, dtype=torch.int32)
        x_2d = _FUSED_ATTN_OP(
            x_2d,
            self.norm1.weight,
            self.norm1.bias,
            self.attn.qkv.weight,
            self.attn.qkv.bias,
            self._v6e_rot_mat_128,
            self.attn.proj.weight,
            self.attn.proj.bias,
            cos_36,
            sin_36,
            cu_dev,
        )
        x_2d = _FUSED_MLP_OP(
            x_2d,
            self.norm2.weight,
            self.norm2.bias,
            self.mlp.linear_fc1.weight,
            self.mlp.linear_fc1.bias,
            self.mlp.linear_fc2.weight,
            self.mlp.linear_fc2.bias,
        )
        return x_2d.unsqueeze(1)
    assert _ORIG_VISION_BLOCK_FORWARD is not None
    return _ORIG_VISION_BLOCK_FORWARD(
        self,
        x,
        cu_seqlens=cu_seqlens,
        rotary_pos_emb_cos=rotary_pos_emb_cos,
        rotary_pos_emb_sin=rotary_pos_emb_sin,
        max_seqlen=max_seqlen,
        sequence_lengths=sequence_lengths,
    )


def maybe_install(model: nn.Module) -> None:
    """Repack vision block weights in place and route blocks to fused ops."""
    global _ORIG_VISION_BLOCK_FORWARD
    if not envs.TPU_V6E_VISION_BACKBONE_FUSION:
        return

    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.models.qwen3_vl import (
        Qwen3_VisionBlock,
        Qwen3_VisionTransformer,
    )
    from vllm.model_executor.utils import replace_parameter

    from vllm_torchtpu.distributed.sequence_parallel import in_out
    from vllm_torchtpu.utils import synchronize_tensors

    towers = [m for m in model.modules() if isinstance(m, Qwen3_VisionTransformer)]
    if not towers:
        return

    eligible_blocks: list[tuple[Any, Any]] = []
    for tower in towers:
        if getattr(tower, "sp_vision", None) is not None:
            logger.info(
                "Skipping TPU_V6E_VISION_BACKBONE_FUSION: TPU_SP_VISION is active."
            )
            continue
        blocks = list(getattr(tower, "blocks", ()))
        if not blocks:
            continue
        ok = True
        for blk in blocks:
            if not isinstance(blk, Qwen3_VisionBlock):
                ok = False
                break
            attn, mlp = blk.attn, blk.mlp
            if not (
                isinstance(blk.norm1, nn.LayerNorm)
                and isinstance(blk.norm2, nn.LayerNorm)
                and abs(float(blk.norm1.eps) - _VIT_EPS) < 1e-9
                and abs(float(blk.norm2.eps) - _VIT_EPS) < 1e-9
                and getattr(attn, "num_attention_heads_per_partition", None)
                == _VIT_HEADS
                and getattr(attn, "hidden_size_per_attention_head", None)
                == _VIT_HEAD_DIM
                and _is_gelu_tanh(mlp.act_fn, tower)
            ):
                ok = False
                break
            for lin, exp_shape in (
                (attn.qkv, (_VIT_HIDDEN, 3 * _VIT_HIDDEN)),
                (attn.proj, (_VIT_HIDDEN, _VIT_HIDDEN)),
                (mlp.linear_fc1, (_VIT_HIDDEN, _VIT_INTER)),
                (mlp.linear_fc2, (_VIT_INTER, _VIT_HIDDEN)),
            ):
                if (
                    not isinstance(
                        getattr(lin, "quant_method", None), UnquantizedLinearMethod
                    )
                    or getattr(lin, "tp_size", 1) != 1
                    or getattr(lin, "bias", None) is None
                    or lin.weight.dtype != torch.bfloat16
                    or lin.bias.dtype != torch.bfloat16
                    or tuple(in_out(lin).shape) != exp_shape
                ):
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            logger.warning(
                "Skipping TPU_V6E_VISION_BACKBONE_FUSION on vision tower: "
                "architecture/layout mismatch."
            )
            continue
        eligible_blocks.append((tower, blocks))

    if not eligible_blocks:
        return

    _ensure_ops_registered()

    if _ORIG_VISION_BLOCK_FORWARD is None:
        _ORIG_VISION_BLOCK_FORWARD = Qwen3_VisionBlock.forward
        Qwen3_VisionBlock.forward = _fused_vision_block_forward

    installed = 0
    for tower, blocks in eligible_blocks:
        device = tower.device
        e4 = torch.eye(4, dtype=torch.bfloat16)
        z4 = torch.zeros((4, 4), dtype=torch.bfloat16)
        blk8 = torch.cat(
            [torch.cat([z4, e4], dim=1), torch.cat([e4, z4], dim=1)], dim=0
        )
        rot_mat_128 = torch.zeros((NUM_LANES, NUM_LANES), dtype=torch.bfloat16)
        for k in range(16):
            rot_mat_128[k * 8 : (k + 1) * 8, k * 8 : (k + 1) * 8] = blk8
        rot_mat_128 = rot_mat_128.to(device=device)
        synchronize_tensors([rot_mat_128])

        for blk in blocks:
            attn, mlp = blk.attn, blk.mlp
            w_qkv_io = (
                in_out(attn.qkv)
                .data.reshape(_VIT_HIDDEN, 3, _VIT_HEADS, _VIT_HEAD_DIM)
                .permute(2, 1, 3, 0)
            )
            b_qkv_raw = attn.qkv.bias.data.reshape(
                3, _VIT_HEADS, _VIT_HEAD_DIM
            ).permute(1, 0, 2)
            wg_list = []
            bg_list = []
            for g in range(2):
                s = g * 8
                wq = w_qkv_io[s : s + 8, 0]
                wk = w_qkv_io[s : s + 8, 1]
                wv = w_qkv_io[s : s + 8, 2]
                bq = b_qkv_raw[s : s + 8, 0]
                bk = b_qkv_raw[s : s + 8, 1]
                bv = b_qkv_raw[s : s + 8, 2]
                wg_list.append(
                    torch.cat(
                        [
                            wq[:, 0:32, :].reshape(256, _VIT_HIDDEN),
                            wq[:, 36:68, :].reshape(256, _VIT_HIDDEN),
                            torch.cat(
                                [wq[:, 32:36, :], wq[:, 68:72, :]], dim=1
                            ).reshape(64, _VIT_HIDDEN),
                            wk[:, 0:32, :].reshape(256, _VIT_HIDDEN),
                            wk[:, 36:68, :].reshape(256, _VIT_HIDDEN),
                            torch.cat(
                                [wk[:, 32:36, :], wk[:, 68:72, :]], dim=1
                            ).reshape(64, _VIT_HIDDEN),
                            wv.reshape(576, _VIT_HIDDEN),
                        ],
                        dim=0,
                    )
                )
                bg_list.append(
                    torch.cat(
                        [
                            bq[:, 0:32].reshape(256),
                            bq[:, 36:68].reshape(256),
                            torch.cat([bq[:, 32:36], bq[:, 68:72]], dim=1).reshape(64),
                            bk[:, 0:32].reshape(256),
                            bk[:, 36:68].reshape(256),
                            torch.cat([bk[:, 32:36], bk[:, 68:72]], dim=1).reshape(64),
                            bv.reshape(576),
                        ],
                        dim=0,
                    )
                )
            w_qkv_g8 = torch.stack(wg_list, dim=0).contiguous()
            b_qkv_g8 = torch.stack(bg_list, dim=0).contiguous()
            w_proj_t = in_out(attn.proj).data.transpose(0, 1).contiguous()
            w_fc1_t = in_out(mlp.linear_fc1).data.transpose(0, 1).contiguous()
            w_fc2_t = in_out(mlp.linear_fc2).data.contiguous()

            replace_parameter(
                attn.qkv, "weight", nn.Parameter(w_qkv_g8, requires_grad=False)
            )
            replace_parameter(
                attn.qkv, "bias", nn.Parameter(b_qkv_g8, requires_grad=False)
            )
            replace_parameter(
                attn.proj, "weight", nn.Parameter(w_proj_t, requires_grad=False)
            )
            replace_parameter(
                mlp.linear_fc1, "weight", nn.Parameter(w_fc1_t, requires_grad=False)
            )
            replace_parameter(
                mlp.linear_fc2, "weight", nn.Parameter(w_fc2_t, requires_grad=False)
            )
            blk.register_buffer("_v6e_rot_mat_128", rot_mat_128, persistent=False)
            blk._v6e_fused_backbone = True
            synchronize_tensors(
                [
                    attn.qkv.weight,
                    attn.qkv.bias,
                    attn.proj.weight,
                    mlp.linear_fc1.weight,
                    mlp.linear_fc2.weight,
                ]
            )
            installed += 1

    logger.info(
        "Installed TPU v6e fused vision blocks on %d blocks.",
        installed,
    )
