# SPDX-License-Identifier: Apache-2.0
"""WS4 drop-in for the `layer` family (mkb/tools/cases.py served_layer, L = 1): one MKB layer (layer.layers_call)
on the served_layer operand dict, returning the served outputs (qkv, residual and every kv_* / idx_* / scale_*).

    mb --arms served_layer1,fn:layer:vllm_torchtpu.kernels.experimental.mkb.layer_adapter:mkb_layer \\
       --pairs served_layer1:mkb_layer --set layers=1

Mapping (per rank, cases.served_layer names -> layer operands):
  qkv, residual -> qkv, res;  cos_sin -> cos_sin (the case feeds cos_sin directly, not positions);
  qkt_00 -> qk_tab;  kv_00 / idx_00 / scale_SS -> kv / idx / sc (scale row0 = 2 * (layer id % 4), static);
  wo_00, so_00 -> o_w, o_s (f32);  norm_w/bias/sh_s1/sh_s2/nw2/sq as mega_moe's wrapper reshapes / casts them;
  sh_w1/sh_w2/wq -> w1/w2/wq;  gate_w/tw/ts -> [1, ...] stacks with l0 = 0;  mask = Kernel A's row mask (all real).
  SMEM plan + table / words / pos: WS2 prologue (StepPlan) from seq_lens, block_tables, cu_q_lens, distribution.
  s_table: oproj_stage.scale_table(), computed eagerly on the device (not inside the jit), captured as a constant.
The caches are written in place (write-through, no aliasing): the returned caches are the operands themselves,
sequenced after the call through an optimization barrier with the call's outputs, so the harness reads the
post-call contents.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk
from vllm_torchtpu.kernels.experimental.mkb import attn_stage, indexer_loop, layer as ly, oproj_stage, prologue
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused, msa_fp4, msa_write
from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as qnr

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
_TABLES = {}


def _s_table(interpret):
    """oproj_stage.scale_table() once per backend, evaluated eagerly (concrete) even when called under a trace."""
    key = jax.default_backend()
    if key not in _TABLES:
        with jax.ensure_compile_time_eval():
            _TABLES[key] = np.asarray(oproj_stage.scale_table())
    return jnp.asarray(_TABLES[key])


def _ka_parts(cfg, t, nq, interpret):
    """mega_moe._build(parts=True) with the served wrapper's arguments (cases.ka_served: KA_SERVED opts + qkvn)."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    o = cases.KA_SERVED
    mp = mk.padded_rows(t)
    assert mp == t, (t, mp)
    bd2_ok = (cfg.h // mk.QB) % 2 == 0 and cfg.fs // mk.QB >= 2
    bd2 = bool(mp >= mk.AUTO_BD2_MIN_ROWS and mp % mk.ROW_PACK != 0) and bd2_ok
    return mk._build(cfg.n, mp, cfg.h, cfg.e, 4, 2 * cfg.is_, cfg.rows, cfg.srows, 2 * cfg.fs, 3, 1e-6, 2.0, True,
                     "bf16", bd2, False, None, "swigluoai", jnp.dtype(BF16), jnp.dtype(jnp.float4_e2m1fn),
                     jnp.dtype(jnp.float8_e4m3fn), bool(interpret), None, None, 1, o["wdma"], o["ar_shot"],
                     bool(o["gate_pre"]), None, 1, "x", frozenset(o["copts"]), False, o["wdma_at"], nq, 1e-6,
                     parts=True)


def mkb_layer(ops: dict, cfg, *, iq_round=True):
    """Per rank: the served_layer (L = 1) operands -> its outputs, through one mkb.layer call."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    if cfg.layers != 1:
        raise ValueError("mkb_layer: served_layer with layers=1 (--set layers=1)")
    l, lid = 0, cfg.first_layer
    row0 = 2 * (lid % 4)
    sn = cases._scale_name(cfg, l)
    w = lambda nm: ops[f"{nm}_{l:02d}"]  # noqa: E731
    qkv, res = ops["qkv"], ops["residual"]
    t, nq = qkv.shape
    h = cfg.h
    kv, idx, sc = w("kv"), w("idx"), ops[sn]
    interpret = cfg.interpret
    dr = cases._dcp_rank()
    sl, bt, cu, dist = ops["seq_lens"], ops["block_tables"], ops["cu_q_lens"], ops["distribution"]

    # WS2 step prologue (positions / rotary cache unused: the case feeds cos_sin itself).
    meta = prologue.StepMeta(seq_lens=sl, block_tables=bt, query_start_loc=cu, request_distribution=dist,
                             positions=jnp.zeros((t,), I32), dcp_rank=dr, cos_sin_cache=ops["cos_sin"])
    plan = prologue.prologue(meta, T=t, cfg=prologue.PrologueCfg(kv_cache=kv, index_cache=idx, dcp=cases.DCP,
                                                                  topk=cases.TOPK, decode_rows=cases.ROWS))
    if not plan.write_fp4:
        raise NotImplementedError(f"mkb_layer: T % 16 == 0 only (fp4 run-table write), got T={t}")
    if plan.attn_table.shape != plan.table.shape:  # padded stream rows: not at the served S * P (128 | P)
        raise NotImplementedError("mkb_layer: one table for the indexer and the fused call")
    pps = bt.shape[0] // sl.shape[0]

    # Stage parts for this layer id (static scale row0).
    k0 = jnp.zeros((t, 1, cases.D), BF16)
    wp = msa_write.write_fp4_runs(kv, idx, sc, row0, k0, k0, k0[:, 0], plan.pages, plan.slots,
                                  max_runs=plan.max_runs, parts=True)
    axis = attn_stage.dcp_partner("x")
    fp = msa_dcp_fused.fused_attend_and_merge(
        dr, jnp.zeros((cases.HQ, t, cases.D), BF16), kv, jnp.zeros((t, 1, pps), F32), sl, bt, cu,
        msa_fp4.with_row0(sc, row0), ops["hadamard"], axis=axis, dcp=cases.DCP, sm_scale=cases.D ** -0.5,
        topk=cases.TOPK, from_scores=cases.FROM, parts=True, interpret=interpret)
    kp = _ka_parts(cfg, t, nq, interpret)
    isc = indexer_loop.scratch_shapes(idx.shape, idx.dtype, plan.table.shape, plan.table.dtype)[0]
    geom = ly.LayerGeom(t=t, h=h, nq_heads=cases.HQ, d=cases.D, rotary=ops["cos_sin"].shape[1], nq=nq,
                        q_pad=plan.q_pad, max_tiles=plan.max_tiles, pages_per_seq=pps, max_runs=plan.max_runs,
                        iq_round=iq_round)
    me = lax.axis_index("x").reshape(1).astype(I32) if interpret else None
    call = ly.layers_call(geom, 1, write_parts=[wp], fused_parts=[fp], ka_parts=kp, idx_scratch=isc,
                          interpret=interpret, me=me)

    partner, factors = (jnp.asarray(m, BF16) for m in qnr._rope_matrices(cases.D, ops["cos_sin"].shape[1]))
    smem = dict(num_runs=plan.num_runs, run_page=plan.run_page, run_lo=plan.run_lo, run_hi=plan.run_hi,
                run_tok0=plan.run_tok0, work=plan.work, tile_info=plan.tile_info, seq_pages=plan.seq_pages,
                nwork=plan.nwork, col=plan.col, sp=plan.sp, l0=jnp.zeros((1,), I32))
    shared = dict(qkv=qkv, res=res, cos_sin=ops["cos_sin"], partner=partner, factors=factors, table=plan.table,
                  words=plan.words, pos=plan.attn_pos, mask=plan.ka_valid.astype(F32).reshape(t, 1),
                  s_table=_s_table(interpret))
    per = dict(qk_tab=w("qkt").astype(F32), kv=kv, idx=idx, sc=sc, o_w=w("wo"), o_s=w("so").reshape(1, h).astype(F32),
               norm_w=w("norm_w").reshape(1, h).astype(F32), bias=w("bias").reshape(1, -1).astype(F32),
               s1=w("sh_s1").reshape(1, -1).astype(F32), s2=w("sh_s2").reshape(1, h).astype(F32),
               w1=w("sh_w1"), w2=w("sh_w2"), nw2=w("nw2").reshape(1, h).astype(F32), wq=w("wq"),
               sq=w("sq").reshape(1, -1).astype(F32))
    stacked = dict(gate_w=w("gate_w")[None], tw=w("tw")[None], ts=w("ts")[None])
    names = ("num_runs", "run_page", "run_lo", "run_hi", "run_tok0", "work", "tile_info", "seq_pages", "nwork",
             "col", "sp", "l0")
    q2, r2 = call(*[smem[n] for n in names], *[shared[n] for n in ly.SHARED], *[per[n] for n in ly.PER_LAYER],
                  *[stacked[n] for n in ly.STACKED])
    # Write-through caches: read them only after the call (barrier ties them to its outputs).
    q2, r2, kv, idx, sc = lax.optimization_barrier((q2, r2, kv, idx, sc))
    return {"qkv": q2, "residual": r2, f"kv_{l:02d}": kv, f"idx_{l:02d}": idx, sn: sc}


# iq rows without the bf16 rounding (XLA excess-precision form of the served pad(rotate(index_q).astype(f32))).
mkb_layer_xp = functools.partial(mkb_layer, iq_round=False)
