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
"""Single-pass VMEM-resident active-expert fused GeGLU-MoE Pallas kernel.

Designed for Gemma 4 26B-A4B MoE (``H=2816, E_local=16, K=8, F=704, GeGLU``),
where each expert's weights fit in a few MB of HBM and the 2-pass HBM-backed
``gmm_v2`` path suffers from ``F=704`` lane misalignment plus permute/combine
HBM round-trips:

- Keeps ``X [B, H]`` and float32 accumulator ``Y_acc [B, H]`` resident in VMEM
  (zero HBM permute, intermediate activation, or combine traffic).
- Builds a compacted SMEM active-expert worklist to skip empty experts.
- Uses load-time ``F`` alignment (``align_geglu_moe_weights``, e.g. ``704->768``)
  for Mosaic 128-lane burst DMA while masking tail ``F`` columns in VPU.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_GEGLU_SQRT_2_OVER_PI = 0.7978845608028654
_GEGLU_CUBIC_COEFF = 0.044715


def _select_f_tile(f_orig: int) -> int:
    return 256 if f_orig > 192 else 128


def align_geglu_moe_weights(
    w_gate: jax.Array,
    w_up: jax.Array,
    w_down: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, int, int]:
    """Pad expert weights once at load time to Mosaic 128/256 DMA alignment.

    Returns ``(wg_pad, wu_pad, wd_pad, h_orig, f_orig)`` so runtime calls pay
    zero per-step HBM padding copies.
    """
    _, h_orig, f_orig = w_gate.shape
    h_pad = ((h_orig + 127) // 128) * 128
    f_tile = _select_f_tile(f_orig)
    f_pad = ((f_orig + f_tile - 1) // f_tile) * f_tile
    ph, pf = h_pad - h_orig, f_pad - f_orig
    if ph == 0 and pf == 0:
        return w_gate, w_up, w_down, h_orig, f_orig
    wg = jnp.pad(w_gate, ((0, 0), (0, ph), (0, pf)))
    wu = jnp.pad(w_up, ((0, 0), (0, ph), (0, pf)))
    wd = jnp.pad(w_down, ((0, 0), (0, pf), (0, ph)))
    return wg, wu, wd, h_orig, f_orig


def vmem_geglu_moe_reference(
    x: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    w_down: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
) -> jax.Array:
    """Exact JAX float32 reference for GeGLU-MoE."""
    num_experts = w_gate.shape[0]
    x_f32 = x.astype(jnp.float32)
    out = jnp.zeros_like(x_f32)
    for e in range(num_experts):
        oh = (topk_ids == e).astype(jnp.float32)
        w_tok = jnp.sum(oh * topk_weights.astype(jnp.float32), axis=-1, keepdims=True)
        g = x_f32 @ w_gate[e].astype(jnp.float32)
        u = x_f32 @ w_up[e].astype(jnp.float32)
        act = jax.nn.gelu(g, approximate=True) * u
        y_e = act @ w_down[e].astype(jnp.float32)
        out = out + w_tok * y_e
    return out.astype(jnp.bfloat16)


def vmem_geglu_moe(
    x: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    w_down: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    *,
    h_orig: int | None = None,
    f_orig: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Single-pass VMEM-resident active-expert fused GeGLU-MoE Pallas kernel.

    Pass ``h_orig`` and ``f_orig`` when weights were pre-aligned at load time
    via ``align_geglu_moe_weights`` to avoid any runtime weight padding.
    """
    b_orig, x_h = x.shape
    num_experts, w_h, w_f = w_gate.shape
    h_true = x_h if h_orig is None else h_orig
    f_true = w_f if f_orig is None else f_orig
    top_k = topk_ids.shape[1]

    b_chunk = (
        min(256, ((b_orig + 127) // 128) * 128)
        if b_orig > 128
        else max(8, ((b_orig + 7) // 8) * 8)
    )
    buf_b = max(128, b_chunk)
    num_b_chunks = (b_orig + b_chunk - 1) // b_chunk
    b_pad = num_b_chunks * b_chunk
    h_pad = ((max(x_h, w_h) + 127) // 128) * 128

    f_tile = _select_f_tile(f_true)
    f_pad = ((max(w_f, f_true) + f_tile - 1) // f_tile) * f_tile
    num_f_tiles = f_pad // f_tile

    m_tile = min(b_chunk, 64)
    tiles_per_e = (b_chunk + m_tile - 1) // m_tile
    max_tiles = max(1, min(num_experts * tiles_per_e, b_chunk * top_k))

    x_in = (
        x
        if (b_pad == b_orig and h_pad == x_h)
        else jnp.pad(x, ((0, b_pad - b_orig), (0, h_pad - x_h)))
    ).astype(jnp.bfloat16)
    ph, pf = h_pad - w_h, f_pad - w_f
    if ph == 0 and pf == 0:
        wg_in, wu_in, wd_in = w_gate, w_up, w_down
    else:
        wg_in = jnp.pad(w_gate, ((0, 0), (0, ph), (0, pf)))
        wu_in = jnp.pad(w_up, ((0, 0), (0, ph), (0, pf)))
        wd_in = jnp.pad(w_down, ((0, 0), (0, pf), (0, ph)))

    ids_pad = (
        topk_ids
        if b_pad == b_orig
        else jnp.pad(topk_ids, ((0, b_pad - b_orig), (0, 0)), constant_values=-1)
    )
    wts_f32 = topk_weights.astype(jnp.float32)
    wts_pad = (
        wts_f32 if b_pad == b_orig else jnp.pad(wts_f32, ((0, b_pad - b_orig), (0, 0)))
    )

    def _build_work(c_ids, c_wts):
        valid_ids = jnp.where((c_ids >= 0) & (c_ids < num_experts), c_ids, -1)
        oh = jax.nn.one_hot(valid_ids, num_experts, dtype=jnp.float32)
        w_eb = jnp.einsum("bk,bke->eb", c_wts, oh)
        act = w_eb != jnp.float32(0.0)
        cnt = jnp.sum(act.astype(jnp.int32), axis=1)
        order = jnp.argsort(~act, axis=1, stable=True).astype(jnp.int32)
        act_o = jnp.take_along_axis(act, order, axis=1)
        tok_s = jnp.pad(
            jnp.where(act_o, order, -1), ((0, 0), (0, m_tile)), constant_values=-1
        )
        wt_s = jnp.pad(
            jnp.where(
                act_o, jnp.take_along_axis(w_eb, order, axis=1), jnp.float32(0.0)
            ),
            ((0, 0), (0, m_tile)),
        )
        e_g = jnp.repeat(jnp.arange(num_experts, dtype=jnp.int32), tiles_per_e)
        s_g = jnp.tile(jnp.arange(tiles_per_e, dtype=jnp.int32) * m_tile, num_experts)
        clen = jnp.clip(cnt[e_g] - s_g, 0, m_tile)
        ctok = jax.vmap(lambda e, s: lax.dynamic_slice(tok_s[e], (s,), (m_tile,)))(
            e_g, s_g
        )
        cwt = jax.vmap(lambda e, s: lax.dynamic_slice(wt_s[e], (s,), (m_tile,)))(
            e_g, s_g
        )
        idx = jnp.argsort(~(clen > 0), stable=True)[:max_tiles]
        wl = jnp.full((max_tiles, 8, 128), -1, dtype=jnp.int32)
        wl = wl.at[:, 0, :m_tile].set(ctok[idx])
        wl = wl.at[:, 0, 64 : 64 + m_tile].set(
            lax.bitcast_convert_type(cwt[idx], jnp.int32)
        )
        return jnp.sum(clen > 0, dtype=jnp.int32), e_g[idx], clen[idx], wl

    n_act, e_wl, m_wl, wl_hbm = jax.vmap(_build_work)(
        ids_pad.reshape(num_b_chunks, b_chunk, top_k),
        wts_pad.reshape(num_b_chunks, b_chunk, top_k),
    )

    def _dma(src, dst, sem, *, wait=False):
        cp = pltpu.make_async_copy(src, dst, sem)
        cp.wait() if wait else cp.start()

    def _moe_kernel(
        x_hbm,
        wg_hbm,
        wu_hbm,
        wd_hbm,
        n_act_s,
        e_wl_s,
        m_wl_s,
        wl_h,
        out_hbm,
        x_ch_v,
        y_acc_v,
        x_t_v,
        acc_tile_v,
        wg_b,
        wu_b,
        wd_b,
        wl_b,
        dma_sem,
        wgu_sems,
        wd_sems,
        wl_sems,
    ):
        del m_wl_s
        c = pl.program_id(0)
        i0, i1, i2 = jnp.int32(0), jnp.int32(1), jnp.int32(2)

        if b_chunk < buf_b:
            x_ch_v[...] = jnp.zeros((buf_b, h_pad), dtype=jnp.bfloat16)
        _dma(
            x_hbm.at[pl.ds(c * b_chunk, b_chunk)],
            x_ch_v.at[pl.ds(0, b_chunk)],
            dma_sem,
            wait=False,
        )
        y_acc_v[...] = jnp.zeros((buf_b, h_pad), dtype=jnp.float32)
        _dma(
            x_hbm.at[pl.ds(c * b_chunk, b_chunk)],
            x_ch_v.at[pl.ds(0, b_chunk)],
            dma_sem,
            wait=True,
        )

        def _wgu_dma(slot, e_v, f_idx, *, wait=False):
            f_off = pl.multiple_of(f_idx * jnp.int32(f_tile), f_tile)
            _dma(
                wg_hbm.at[e_v, :, pl.ds(f_off, f_tile)],
                wg_b.at[slot],
                wgu_sems.at[slot, 0],
                wait=wait,
            )
            _dma(
                wu_hbm.at[e_v, :, pl.ds(f_off, f_tile)],
                wu_b.at[slot],
                wgu_sems.at[slot, 1],
                wait=wait,
            )

        def _wd_dma(slot, e_v, f_idx, *, wait=False):
            f_off = pl.multiple_of(f_idx * jnp.int32(f_tile), f_tile)
            _dma(
                wd_hbm.at[e_v, pl.ds(f_off, f_tile), :],
                wd_b.at[slot],
                wd_sems.at[slot],
                wait=wait,
            )

        @pl.when(n_act_s[c] > 0)
        def _run_active():
            n_tiles = n_act_s[c]
            _dma(wl_h.at[c, i0], wl_b.at[0], wl_sems.at[0], wait=False)
            _wgu_dma(0, e_wl_s[c, 0], i0, wait=False)
            _wd_dma(0, e_wl_s[c, 0], i0, wait=False)

            b_iota = lax.broadcasted_iota(jnp.int32, (1, buf_b), 1)
            f_iota = lax.broadcasted_iota(jnp.int32, (m_tile, f_tile), 1)

            def _tile_body(t_idx, _):
                ms = lax.rem(t_idx, i2)
                mn = i1 - ms
                e_cur = e_wl_s[c, t_idx]
                _dma(wl_h.at[c, t_idx], wl_b.at[ms], wl_sems.at[ms], wait=True)
                tok_v = wl_b[ms, 0, :m_tile][:, None]
                wt_v = lax.bitcast_convert_type(
                    wl_b[ms, 0, 64 : 64 + m_tile], jnp.float32
                )[:, None]

                @pl.when(t_idx + i1 < n_tiles)
                def _pref_wl():
                    _dma(
                        wl_h.at[c, t_idx + i1],
                        wl_b.at[mn],
                        wl_sems.at[mn],
                        wait=False,
                    )

                gather_mat = (tok_v == b_iota).astype(jnp.bfloat16)
                x_t_v[...] = lax.dot_general(
                    gather_mat,
                    x_ch_v[...],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                ).astype(jnp.bfloat16)
                acc_tile_v[...] = jnp.zeros((m_tile, h_pad), dtype=jnp.float32)

                def _f_body(f_idx, _):
                    step_id = t_idx * jnp.int32(num_f_tiles) + f_idx
                    cur_s = lax.rem(step_id, i2)
                    nxt_s = i1 - cur_s

                    @pl.when(f_idx + i1 < jnp.int32(num_f_tiles))
                    def _pref_next_f():
                        _wgu_dma(nxt_s, e_cur, f_idx + i1, wait=False)
                        _wd_dma(nxt_s, e_cur, f_idx + i1, wait=False)

                    @pl.when(
                        (f_idx + i1 == jnp.int32(num_f_tiles)) & (t_idx + i1 < n_tiles)
                    )
                    def _pref_next_e():
                        _wgu_dma(nxt_s, e_wl_s[c, t_idx + i1], i0, wait=False)
                        _wd_dma(nxt_s, e_wl_s[c, t_idx + i1], i0, wait=False)

                    _wgu_dma(cur_s, e_cur, f_idx, wait=True)
                    g = lax.dot_general(
                        x_t_v[...],
                        wg_b[cur_s],
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    u = lax.dot_general(
                        x_t_v[...],
                        wu_b[cur_s],
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    act = (
                        jnp.float32(0.5)
                        * g
                        * (
                            jnp.float32(1.0)
                            + jnp.tanh(
                                jnp.float32(_GEGLU_SQRT_2_OVER_PI)
                                * (g + jnp.float32(_GEGLU_CUBIC_COEFF) * g * g * g)
                            )
                        )
                    ) * u
                    if f_pad != f_true:
                        act = jnp.where(
                            f_idx * jnp.int32(f_tile) + f_iota < jnp.int32(f_true),
                            act,
                            jnp.float32(0.0),
                        )

                    _wd_dma(cur_s, e_cur, f_idx, wait=True)
                    acc_tile_v[...] = acc_tile_v[...] + lax.dot_general(
                        act.astype(jnp.bfloat16),
                        wd_b[cur_s],
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )

                lax.fori_loop(i0, jnp.int32(num_f_tiles), _f_body, None)

                acc_w = (acc_tile_v[...] * wt_v).astype(jnp.bfloat16)
                scatter_mat = (tok_v == b_iota).astype(jnp.bfloat16)
                y_acc_v[...] = y_acc_v[...] + lax.dot_general(
                    scatter_mat,
                    acc_w,
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )

            lax.fori_loop(i0, n_tiles, _tile_body, None)

        x_ch_v[pl.ds(0, b_chunk)] = y_acc_v[:b_chunk].astype(jnp.bfloat16)
        _dma(
            x_ch_v.at[pl.ds(0, b_chunk)],
            out_hbm.at[pl.ds(c * b_chunk, b_chunk)],
            dma_sem,
            wait=False,
        )
        _dma(
            x_ch_v.at[pl.ds(0, b_chunk)],
            out_hbm.at[pl.ds(c * b_chunk, b_chunk)],
            dma_sem,
            wait=True,
        )

    out = pl.pallas_call(
        _moe_kernel,
        out_shape=jax.ShapeDtypeStruct((b_pad, h_pad), jnp.bfloat16),
        grid=(num_b_chunks,),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 4
        + [pl.BlockSpec(memory_space=pltpu.SMEM)] * 3
        + [pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=[
            pltpu.VMEM((buf_b, h_pad), jnp.bfloat16),
            pltpu.VMEM((buf_b, h_pad), jnp.float32),
            pltpu.VMEM((m_tile, h_pad), jnp.bfloat16),
            pltpu.VMEM((m_tile, h_pad), jnp.float32),
            pltpu.VMEM((2, h_pad, f_tile), jnp.bfloat16),
            pltpu.VMEM((2, h_pad, f_tile), jnp.bfloat16),
            pltpu.VMEM((2, f_tile, h_pad), jnp.bfloat16),
            pltpu.VMEM((2, 8, 128), jnp.int32),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((2, 2)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        compiler_params=(
            None
            if interpret
            else pltpu.CompilerParams(dimension_semantics=("parallel",))
        ),
        interpret=interpret,
    )(x_in, wg_in, wu_in, wd_in, n_act, e_wl, m_wl, wl_hbm)
    return out[:b_orig, :h_true]
