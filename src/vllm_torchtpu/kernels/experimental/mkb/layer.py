# SPDX-License-Identifier: Apache-2.0
"""MKB S1: one full Kernel A decode layer in one gridless call, per TP rank under the 1-D TP mesh.

  qkv_in -> qk_norm_rope -> fp4 KV/index write (write-through) -> index_q rotate -> indexer (gridless loop)
  -> score-row gather -> q rotate -> fused DCP attention -> o_proj (split e4m3) -> Kernel A (AR1, norm, router,
  shared + routed experts, AR2, next layer's add + norm + qkv)  -> (next qkv, residual)

Every stage is the served kernel body through stage.run except the two rotations and o_proj (new in-kernel
arithmetic, WS3 owns their TPU-bitwise check). Layer-invariant metadata comes from the XLA step prologue (StepPlan,
DESIGN.md "WS2 step-prologue contract"). T % 16 == 0 (the fp4 write path; T8 = WS later).

Operand groups (all HBM / ANY unless noted; SMEM = scalar prefetch):
  SMEM:  run tables (num_runs[1], run_page/lo/hi/tok0[max_runs]), indexer work/tile_info/seq_pages/nwork, col[T], fused sp[7]
  act:   qkv_in [T, nq] bf16, residual [T, H] bf16
  attn:  cos_sin [T, 64] bf16, qk_table [11, 128] f32, partner [128,128] bf16, factors [2,64,128] bf16,
         kv / index / scale caches (written in place), table i32[S*P], words i32[T,3], pos i32[1,128]
  oproj: o_w e4m3 [Hl*D, H], o_s f32 [1, H]
  ka:    norm_w, bias, sh_s1, sh_s2 (VMEM-staged), gate_w, sh_w1, sh_w2, tw, ts (HBM), nw2, wq (HBM), sq
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk
from vllm_torchtpu.kernels.experimental.mkb import attn_stage, indexer_loop, stage
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused
from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as qnr

F32, BF16, E4M3 = jnp.float32, jnp.bfloat16, jnp.float8_e4m3fn
_E4M3_MAX, _SPLIT_LO = 448.0, 16.0


# ---- new in-kernel arithmetic (WS3 validates TPU bits; served references in the docstrings) ----

def rotate_rows(x, h):
    """msa_fp4.rotate_queries: bf16(dot(x, H) f32 * (1/n)) for bf16 rows x [R, n], H bf16 [n, n]."""
    n = x.shape[-1]
    return (jnp.dot(x, h, preferred_element_type=F32) * (1.0 / n)).astype(BF16)


def oproj_split(x, w, w_scale):
    """fp8_split.split_e4m3_matmul for bf16 x [T, K], e4m3 w [K, N], power-of-two w_scale f32 [1, N]."""
    t = x.shape[0]
    x2 = x.astype(F32)
    amax = jnp.max(jnp.abs(x2), axis=-1, keepdims=True)
    amax = jnp.where(amax > 0, amax, 1.0)
    s = jnp.exp2(jnp.ceil(jnp.log2(amax / _E4M3_MAX)))
    xs = x2 / s
    hi = xs.astype(E4M3)
    lo = ((xs - hi.astype(F32)) * _SPLIT_LO).astype(E4M3)
    y = jnp.dot(jnp.concatenate([hi, lo], axis=0), w, preferred_element_type=F32)
    out = (y[:t] + y[t:] * (1.0 / _SPLIT_LO)) * s
    return out.astype(BF16) * w_scale.astype(BF16)


# ---- geometry ----

@dataclasses.dataclass(frozen=True)
class LayerGeom:
    t: int                 # decode rows (T)
    h: int = 6144
    nq_heads: int = 8      # per-rank query heads
    d: int = 128
    rotary: int = 64
    nq: int = 1536         # qkv width per rank (q 1024 + k, v, iq, ik)
    eps: float = 1e-6
    q_pad: int = 512       # indexer query-row padding (StepPlan / cfg)
    max_tiles: int = 62
    pages_per_seq: int = 4096
    max_runs: int = 16


def _sylvester(n, dtype):
    return msa_dcp_fused._sylvester(n, dtype)


def layer_call(geom, *, write_parts, fused_parts, ka_parts, idx_scratch, interpret=False, me=None):
    """Build the parent pallas_call for one KA layer. *_parts are the stage declarations built at trace time from
    the served factories (write_fp4_runs(parts=True), fused_attend_and_merge(parts=True), mega_moe._build(parts=True,
    nq=geom.nq)); idx_scratch = indexer_loop.scratch_shapes(...)[0]."""
    g = geom
    t, h, d, hl = g.t, g.h, g.d, g.nq_heads
    n_sp_write, n_sp_idx = 5, 4
    n_fused_sp = fused_parts.num_sp

    def parent(*refs):
        it = iter(refs)
        take = lambda n: [next(it) for _ in range(n)]  # noqa: E731
        if me is not None:
            fused_parts.kern.keywords["axis"].me_ref = next(it)
        wr_sp = take(n_sp_write)
        work_s, tinfo_s, spages_s, nwork_s = take(n_sp_idx)
        (col_s,) = take(1)
        fsp = take(n_fused_sp)
        (qkv_in, res_in, cos_sin, qk_tab, partner, factors, kv_c, idx_c, sc_c, table, words, pos,
         o_w, o_s) = take(14)
        ka_ops = take(9)       # norm_w, bias, sh_s1, sh_s2, gate_w, sh_w1, sh_w2, tw, ts (+ mask built below)
        nw2, wq, sq = take(3)
        mask_hbm = next(it)
        qkv_out, res_out = take(2)
        # carried VMEM (parent scratch)
        (q_v, k_v, v_v, iq_v, ik_v, qrot_v, qrows_v, scores_v, attn_v, xa_v, res_v, sem) = take(12)

        def cp(src, dst, i=0):
            c = pltpu.make_async_copy(src, dst, sem.at[i]); c.start(); c.wait()

        # 0. activations in
        cp(res_in, res_v)

        # 1. qk_norm_rope (served body, all-VMEM operands)
        rope = functools.partial(qnr._kernel, num_heads=hl, num_kv_heads=1, head_dim=d, rotary_dim=g.rotary,
                                 eps=g.eps, q_head_major=True)
        stage.run(rope, [stage.ToVmem(qkv_in), stage.ToVmem(cos_sin), stage.ToVmem(qk_tab), stage.ToVmem(partner),
                         stage.ToVmem(factors)], [q_v, k_v, v_v, iq_v, ik_v], ())

        # 2. fp4 write of k / v / index_k, write-through into the caches (in == out refs)
        stage.run(write_parts["kern"], [k_v, v_v, ik_v, kv_c, idx_c, sc_c], [kv_c, idx_c, sc_c],
                  write_parts["scratch"], lead=tuple(wr_sp))

        # 3. index_q rotate -> f32 query rows (+ q_pad zero rows); q rotate
        hmat = _sylvester(d, BF16)
        qrows_v[...] = jnp.zeros(qrows_v.shape, F32)
        qrows_v[pl.ds(0, t), :] = rotate_rows(iq_v[...], hmat).astype(F32)
        for i in range(hl):
            qrot_v[i] = rotate_rows(q_v[i], hmat)

        # 4. indexer (gridless loop) + gather of each token's score row, under one scoped region (8 MB out block)
        def idx_region(out_v, *scr):
            indexer_loop.block_scores_loop_body(work_s, tinfo_s, spages_s, nwork_s, qrows_v, idx_c, table, out_v,
                                                *scr)

            def row(i, c):
                scores_v[pl.ds(i, 1), :] = out_v[pl.ds(col_s[i], 1), :]
                return c
            lax.fori_loop(0, t, row, 0)
        pl.run_scoped(idx_region, pltpu.VMEM((g.max_tiles * 8, g.pages_per_seq), F32), *idx_scratch)

        # 5. fused DCP attention (served body): operands sp | q, scores, words, pos, table, kv, scale
        stage.run(fused_parts.kern, [qrot_v, scores_v, stage.ToVmem(words), stage.ToVmem(pos), table, kv_c, sc_c],
                  [attn_v], fused_parts.scratch, lead=tuple(fsp))

        # 6. o_proj (split e4m3) -> this rank's partial [T, H]
        def oproj_region(w_v, s_v, sem2):
            c1 = pltpu.make_async_copy(o_w, w_v, sem2.at[0]); c2 = pltpu.make_async_copy(o_s, s_v, sem2.at[1])
            c1.start(); c2.start(); c1.wait(); c2.wait()
            xa_v[...] = oproj_split(attn_v[...], w_v[...], s_v[...])
        pl.run_scoped(oproj_region, pltpu.VMEM(o_w.shape, o_w.dtype), pltpu.VMEM(o_s.shape, F32),
                      pltpu.SemaphoreType.DMA((2,)))

        # 7. Kernel A with qkvn (served body): operands xa, res, nw, bias, mask, s1, s2 | gw, w1, w2, tw, ts | nw2, wq, sq
        nw, bias, s1, s2, gw, w1, w2, tw, ts = ka_ops
        ops = [xa_v, res_v, stage.ToVmem(nw), stage.ToVmem(bias), stage.ToVmem(mask_hbm), stage.ToVmem(s1),
               stage.ToVmem(s2), gw, w1, w2, tw, ts, stage.ToVmem(nw2), wq, stage.ToVmem(sq)]
        stage.run(ka_parts.kern, ops, [stage.ToVmem(qkv_out), stage.ToVmem(res_out)], ka_parts.scratch,
                  lead=(None, None))

    n_smem = (me is not None) + n_sp_write + n_sp_idx + 1 + n_fused_sp
    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    n_any = 14 + 9 + 3 + 1
    scratch = [pltpu.VMEM((hl, t, d), BF16)] + [pltpu.VMEM((t, d), BF16)] * 4 + [
        pltpu.VMEM((hl, t, d), BF16), pltpu.VMEM((t + g.q_pad, d), F32), pltpu.VMEM((t, g.pages_per_seq), F32),
        pltpu.VMEM((t, hl * d), BF16), pltpu.VMEM((t, h), BF16), pltpu.VMEM((t, h), BF16),
        pltpu.SemaphoreType.DMA((1,))]
    vmem = (max(ka_parts.vmem_used, fused_parts.vmem_limit) + (24 << 20))
    extra = {"interpret": True} if interpret else {}
    return pl.pallas_call(
        parent, **extra,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=n_smem, grid=(1,), in_specs=[anyspec] * n_any,
            out_specs=(anyspec, anyspec), scratch_shapes=scratch),
        out_shape=(jax.ShapeDtypeStruct((t, g.nq), BF16), jax.ShapeDtypeStruct((t, h), BF16)),
        compiler_params=pltpu.CompilerParams(collective_id=ka_parts.collective_id,
                                             vmem_limit_bytes=min(vmem, 60 << 20),
                                             disable_bounds_checks=True),
        name=f"mkb_layer_ka-t{t}",
    )
