# SPDX-License-Identifier: Apache-2.0
"""WS4 drop-in for the `layer` family (mkb/tools/cases.py served_layer, L = 1): one MKB layer (layer.layers_call)
on the served_layer operand dict, returning the served outputs (qkv, residual and every kv_* / idx_* / scale_*).

    mb --arms served_layer1,fn:layer:vllm_torchtpu.kernels.experimental.mkb.layer_adapter:mkb_layer \\
       --pairs served_layer1:mkb_layer --set layers=1

Mapping (per rank, cases.served_layer names -> layer operands):
  qkv, residual -> qkv, res;  cos_sin -> cos_sin (the case feeds cos_sin directly, not positions);
  qkt_00 -> qk_tab;  kv_00 / idx_00 / scale_SS -> kv / idx / sc (scale row0 = 2 * (layer id % 4), static);
  wo_00, so_00 -> o_w, o_s (f32);  norm_w/bias/sh_s1/sh_s2/nw2/sq as mega_moe's wrapper reshapes / casts them;
  sh_w1/sh_w2/wq -> w1/w2/wq;  tw/ts -> [1, ...] stacks (gate_w per-layer) with l0 = 0;  mask = Kernel A's row mask (all real).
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


def _ka_parts(cfg, t, nq, interpret, wdma_at=None, hier=None):
    """mega_moe._build(parts=True) with the served wrapper's arguments (cases.ka_served: KA_SERVED opts + qkvn);
    wdma_at overrides KA_SERVED's (entry | bar | ar1: where Kernel A starts its router / shared weight DMAs)."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    o = dict(cases.KA_SERVED, **({"wdma_at": wdma_at} if wdma_at else {}))
    mp = mk.padded_rows(t)
    assert mp == t, (t, mp)
    bd2_ok = (cfg.h // mk.QB) % 2 == 0 and cfg.fs // mk.QB >= 2
    bd2 = bool(mp >= mk.AUTO_BD2_MIN_ROWS and mp % mk.ROW_PACK != 0) and bd2_ok
    return mk._build(cfg.n, mp, cfg.h, cfg.e, 4, 2 * cfg.is_, cfg.rows, cfg.srows, 2 * cfg.fs, 3, 1e-6, 2.0, True,
                     "bf16", bd2, False, None, "swigluoai", jnp.dtype(BF16), jnp.dtype(jnp.float4_e2m1fn),
                     jnp.dtype(jnp.float8_e4m3fn), bool(interpret), None, hier, 1, o["wdma"], o["ar_shot"],
                     bool(o["gate_pre"]), None, 1, "x", frozenset(o["copts"]), False, o["wdma_at"], nq, 1e-6,
                     parts=True)


PROBE_STAGES = ("rope", "write", "rot", "idx", "fused", "oproj", "ka")


def _probe(cfg):
    """cfg.probe ("idx+fused", "all", "" / "none") -> layers_call's timing-only removal set (wrong numbers)."""
    names = {x for x in str(getattr(cfg, "probe", "") or "").split("+") if x and x != "none"}
    if "all" in names:
        names = set(PROBE_STAGES)
    bad = names - set(PROBE_STAGES) - {"oproj_dot", "oproj_zero"}
    if bad:
        raise ValueError(f"probe: unknown stages {sorted(bad)}")
    return frozenset(names)


def write_plan(plan, num_pages, max_num_seqs):
    """The write's run tables: the prologue's at T % 16 == 0 (the served fp4 path), else the 16-row-padded batch
    (layer.padded_write_plan: padding rows have page -1)."""
    if plan.write_fp4:
        return dict(tables=(plan.num_runs, plan.run_page, plan.run_lo, plan.run_hi, plan.run_tok0),
                    pages=plan.pages, slots=plan.slots, max_runs=plan.max_runs)
    max_runs, tables, pages_p, slots_p = ly.padded_write_plan(plan.pages, plan.slots, num_pages, max_num_seqs)
    return dict(tables=tables, pages=pages_p, slots=slots_p, max_runs=max_runs)


def mkb_layer(ops: dict, cfg, *, iq_round=True, debug=False, row0_shift=0, glue_only=False):
    """Per rank: the served_layer (L = 1) operands -> its outputs, through one mkb.layer call."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    if cfg.layers != 1:
        raise ValueError("mkb_layer: served_layer with layers=1 (--set layers=1)")
    l, lid = 0, cfg.first_layer
    row0 = (2 * (lid % 4) + row0_shift) % 8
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
    wpl = write_plan(plan, kv.shape[0], sl.shape[0])
    if plan.attn_table.shape != plan.table.shape:  # padded stream rows: not at the served S * P (128 | P)
        raise NotImplementedError("mkb_layer: one table for the indexer and the fused call")
    pps = bt.shape[0] // sl.shape[0]

    # Stage parts for this layer id (static scale row0).
    k0 = jnp.zeros((ly.write_rows(t), 1, cases.D), BF16)
    wp = msa_write.write_fp4_runs(kv, idx, sc, row0, k0, k0, k0[:, 0], wpl["pages"], wpl["slots"],
                                  max_runs=wpl["max_runs"], parts=True)
    axis = attn_stage.dcp_partner("x")
    fp = msa_dcp_fused.fused_attend_and_merge(
        dr, jnp.zeros((cases.HQ, t, cases.D), BF16), kv, jnp.zeros((t, 1, pps), F32), sl, bt, cu,
        msa_fp4.with_row0(sc, row0), ops["hadamard"], axis=axis, dcp=cases.DCP, sm_scale=cases.D ** -0.5,
        topk=cases.TOPK, from_scores=cases.FROM, parts=True, interpret=interpret)
    kp = _ka_parts(cfg, t, nq, interpret)
    isc, idx_opts = indexer_loop.stage_config(idx.shape, idx.dtype, plan.table.shape, plan.table.dtype,
                                              plan.pages_per_step)
    geom = ly.LayerGeom(t=t, h=h, nq_heads=cases.HQ, d=cases.D, rotary=ops["cos_sin"].shape[1], nq=nq,
                        q_pad=plan.q_pad, max_tiles=plan.max_tiles, pages_per_seq=pps, max_runs=wpl["max_runs"],
                        iq_round=iq_round, e=cfg.e, is2=2 * cfg.is_,
                        oproj_at=getattr(cfg, "oproj_at", "entry"), oproj_mode=getattr(cfg, "oproj_mode", "value"),
                        oproj_ntile=getattr(cfg, "oproj_ntile", 1), idx_opts=idx_opts)
    me = lax.axis_index("x").reshape(1).astype(I32) if interpret else None
    call = ly.layers_call(geom, 1, write_parts=[wp], fused_parts=[fp], ka_parts=kp, idx_scratch=isc,
                          interpret=interpret, me=me, debug=debug, probe=_probe(cfg))

    partner, factors = (jnp.asarray(m, BF16) for m in qnr._rope_matrices(cases.D, ops["cos_sin"].shape[1]))
    smem = dict(zip(("num_runs", "run_page", "run_lo", "run_hi", "run_tok0"), wpl["tables"]),
                work=plan.work, tile_info=plan.tile_info, seq_pages=plan.seq_pages,
                nwork=plan.nwork, col=plan.col, sp=plan.sp, l0=jnp.zeros((1,), I32))
    shared = dict(qkv=qkv, res=res, cos_sin=ops["cos_sin"], partner=partner, factors=factors, table=plan.table,
                  words=plan.words, pos=plan.attn_pos, mask=plan.ka_valid.astype(F32).reshape(t, 1),
                  s_table=_s_table(interpret))
    def small(nm, src):  # the load-time [1, X] f32 operand when the case provides it (precast), else cast here
        key = f"{nm}_{l:02d}"
        if key in ops and ops[key].ndim == 2 and ops[key].dtype == F32:  # precast [1, X] f32 (load time)
            return ops[key]
        return w(src).reshape(1, -1).astype(F32)  # raw per-layer operand (same key in the plain case)
    per = dict(qk_tab=w("qkt").astype(F32), kv=kv, idx=idx, sc=sc, o_w=w("wo"), o_s=small("o_s", "so"),
               norm_w=small("norm_w", "norm_w"), bias=small("bias", "bias"), s1=small("s1", "sh_s1"),
               s2=small("s2", "sh_s2"), w1=w("sh_w1"), w2=w("sh_w2"), nw2=small("nw2", "nw2"), wq=w("wq"),
               sq=small("sq", "sq"), gate_w=w("gate_w"))
    if "s_table" in ops:  # built once at load
        shared["s_table"] = ops["s_table"]
    stacked = dict(tw=w("tw")[None], ts=w("ts")[None])
    names = ("num_runs", "run_page", "run_lo", "run_hi", "run_tok0", "work", "tile_info", "seq_pages", "nwork",
             "col", "sp", "l0")
    if glue_only:  # timing: the XLA side of the call only (prologue + operand casts), every operand kept live
        args = [*[smem[n] for n in names], *[shared[n] for n in ly.SHARED], *[per[n] for n in ly.PER_LAYER],
                *[stacked[n] for n in ly.STACKED]]
        big = {id(x) for x in (*[per[n] for n in ("kv", "idx", "sc", "o_w", "w1", "w2", "wq", "gate_w")],
                               *stacked.values(), qkv, res)}
        live = sum(a.reshape(-1)[0].astype(F32) for a in args if a.size and id(a) not in big)  # computed by XLA
        return {"qkv": qkv, "residual": res + (live * 0).astype(BF16), f"kv_{l:02d}": kv, f"idx_{l:02d}": idx,
                sn: sc}
    q2, r2, *dbg = call(*[smem[n] for n in names], *[shared[n] for n in ly.SHARED],
                        *[per[n] for n in ly.PER_LAYER], *[stacked[n] for n in ly.STACKED])
    # Write-through caches: read them only after the call (barrier ties them to its outputs).
    q2, r2, kv, idx, sc = lax.optimization_barrier((q2, r2, kv, idx, sc))
    out = {"qkv": q2, "residual": r2, f"kv_{l:02d}": kv, f"idx_{l:02d}": idx, sn: sc}
    out.update(zip(ly.DEBUG_OUTPUTS, dbg))
    return out


def mkb_ep_layer(ops: dict, cfg, *, iq_round=True, negctl=False, debug=False, stack=()):
    """Per rank: the served_ep_layer operands -> its outputs through one mkb.layer call with moe=EpMoe (WS5).
    negctl: the EP expert slots rolled by one in the stack (another expert's weights) -> outputs must differ.
    stack: STACKABLE groups passed as stacks: a 2-row stack [another layer's, this layer's] read with
    stack_offset 1 (the o_proj / shared stacks' row space differs from the EP copies')."""
    from vllm_torchtpu.kernels.experimental.mkb import ep_layer
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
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
    meta = prologue.StepMeta(seq_lens=sl, block_tables=bt, query_start_loc=cu, request_distribution=dist,
                             positions=jnp.zeros((t,), I32), dcp_rank=dr, cos_sin_cache=ops["cos_sin"])
    plan = prologue.prologue(meta, T=t, cfg=prologue.PrologueCfg(kv_cache=kv, index_cache=idx, dcp=cases.DCP,
                                                                  topk=cases.TOPK, decode_rows=cases.ROWS))
    wpl = write_plan(plan, kv.shape[0], sl.shape[0])
    pps = bt.shape[0] // sl.shape[0]
    k0 = jnp.zeros((ly.write_rows(t), 1, cases.D), BF16)
    wp = msa_write.write_fp4_runs(kv, idx, sc, row0, k0, k0, k0[:, 0], wpl["pages"], wpl["slots"],
                                  max_runs=wpl["max_runs"], parts=True)
    fp = msa_dcp_fused.fused_attend_and_merge(
        dr, jnp.zeros((cases.HQ, t, cases.D), BF16), kv, jnp.zeros((t, 1, pps), F32), sl, bt, cu,
        msa_fp4.with_row0(sc, row0), ops["hadamard"], axis=attn_stage.dcp_partner("x"), dcp=cases.DCP,
        sm_scale=cases.D ** -0.5, topk=cases.TOPK, from_scores=cases.FROM, parts=True, interpret=interpret)
    mv = w("ep_rx_moves")
    moe = ep_layer.ep_stage(n=cfg.n, t=t, h=h, f=cases.EP_F, e=cfg.e, is2=w("sh_w1").shape[1], num_experts=cfg.e,
                            local=cases.EP_LOCAL, groups=cases.EP_G, num_moves=mv.shape[0] // 2, rank_axis="x",
                            nq=nq, gate_dtype=w("gate_w").dtype, sw_dtype=w("sh_w1").dtype, interpret=interpret)
    isc, idx_opts = indexer_loop.stage_config(idx.shape, idx.dtype, plan.table.shape, plan.table.dtype,
                                              plan.pages_per_step)
    geom = ly.LayerGeom(t=t, h=h, nq_heads=cases.HQ, d=cases.D, rotary=ops["cos_sin"].shape[1], nq=nq,
                        q_pad=plan.q_pad, max_tiles=plan.max_tiles, pages_per_seq=pps, max_runs=wpl["max_runs"],
                        iq_round=iq_round, e=cfg.e, is2=w("sh_w1").shape[1],
                        oproj_at=getattr(cfg, "oproj_at", "entry"), idx_opts=idx_opts)
    me = lax.axis_index("x").reshape(1).astype(I32) if interpret else None
    call = ly.layers_call(geom, 1, write_parts=[wp], fused_parts=[fp], ka_parts=None, idx_scratch=isc,
                          interpret=interpret, me=me, moe=moe, debug=debug, stack=tuple(stack),
                          stack_offset={n: 1 for n in stack})
    partner, factors = (jnp.asarray(m, BF16) for m in qnr._rope_matrices(cases.D, ops["cos_sin"].shape[1]))
    smem = dict(zip(("num_runs", "run_page", "run_lo", "run_hi", "run_tok0"), wpl["tables"]),
                work=plan.work, tile_info=plan.tile_info, seq_pages=plan.seq_pages,
                nwork=plan.nwork, col=plan.col, sp=plan.sp, l0=jnp.zeros((1,), I32))
    shared = dict(qkv=qkv, res=res, cos_sin=ops["cos_sin"], partner=partner, factors=factors, table=plan.table,
                  words=plan.words, pos=plan.attn_pos, mask=plan.ka_valid.astype(F32).reshape(t, 1),
                  s_table=_s_table(interpret))
    per = dict(qk_tab=w("qkt").astype(F32), kv=kv, idx=idx, sc=sc, o_w=w("wo"), o_s=w("so").reshape(1, h).astype(F32),
               norm_w=w("norm_w").reshape(1, h).astype(F32), s1=w("sh_s1").reshape(1, -1).astype(F32),
               s2=w("sh_s2").reshape(1, h).astype(F32), w1=w("sh_w1"), w2=w("sh_w2"),
               nw2=w("nw2").reshape(1, h).astype(F32), wq=w("wq"), sq=w("sq").reshape(1, -1).astype(F32))
    w13 = jnp.roll(w("ep_w13"), 1, axis=0) if negctl else w("ep_w13")
    stacked = dict(ep_gate=w("gate_w")[None], ep_bias=w("bias").reshape(1, 1, -1).astype(F32),
                   ep_w13=w13[None], ep_s13=w("ep_s13")[None], ep_w2=w("ep_w2")[None],
                   ep_s2=w("ep_s2")[None], ep_rx_moves=mv[None])
    for n in stack:  # row 0: a perturbed copy (must not be read), row 1: this layer's; vectors as [L, X] (layout)
        v = per[n][0] if per[n].shape[0] == 1 else per[n]
        stacked[n] = jnp.stack([v * 2 if v.dtype != jnp.float8_e4m3fn else v[::-1], v])
    per_n, stk_n = ly.operand_groups(moe, tuple(stack))
    names = ("num_runs", "run_page", "run_lo", "run_hi", "run_tok0", "work", "tile_info", "seq_pages", "nwork",
             "col", "sp", "l0")
    q2, r2, *dbg = call(*[smem[n] for n in names], *[shared[n] for n in ly.SHARED], *[per[n] for n in per_n],
                        *[stacked[n] for n in stk_n])
    q2, r2, kv, idx, sc = lax.optimization_barrier((q2, r2, kv, idx, sc))
    out = {"qkv": q2, "residual": r2, f"kv_{l:02d}": kv, f"idx_{l:02d}": idx, sn: sc}
    out.update(zip(ly.DEBUG_OUTPUTS, dbg))
    return out


mkb_ep_layer_negctl = functools.partial(mkb_ep_layer, negctl=True)
# o_proj (and, once Kernel A takes the shared stacks whole, the shared expert) from [L, ...] stacks (WS8 / 33).
mkb_ep_layer_ostack = functools.partial(mkb_ep_layer, stack=("o_w", "o_s"))
mkb_ep_layer_allstack = functools.partial(mkb_ep_layer, stack=("o_w", "o_s", "w1", "w2", "s1", "s2"))


# iq rows without the bf16 rounding (XLA excess-precision form of the served pad(rotate(index_q).astype(f32))).
mkb_layer_xp = functools.partial(mkb_layer, iq_round=False)
# Negative control: the wrong scale row (another layer's) -> scale cache, KV dequant and outputs must differ.
mkb_layer_negctl = functools.partial(mkb_layer, row0_shift=2)


# ---- bitwise localization: served chain vs MKB with the per-stage intermediates (layers_call debug=True) ----

def _served_dbg_fn(cfg, o):
    """cases.served_layer (L = 1) with the stage intermediates as extra outputs (same ops, same order)."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp
    l, row0 = 0, 2 * (cfg.first_layer % 4)
    sn = cases._scale_name(cfg, l)
    w = lambda nm: o[f"{nm}_{l:02d}"]  # noqa: E731
    sl, bt, cu, dist = o["seq_lens"], o["block_tables"], o["cu_q_lens"], o["distribution"]
    q, k, v, iq, ik = qnr.qk_norm_rope(o["qkv"], o["cos_sin"], w("qkt"), num_heads=cases.HQ, num_kv_heads=1,
                                       head_dim=cases.D, eps=1e-6, q_head_major=True, interpret=cfg.interpret)
    dr = cases._dcp_rank()
    kv, idx, sc_v, scores = msa_dcp.msa_write_and_candidates_dcp(
        k[:, None], v[:, None], iq[:, None], ik, w("kv"), w("idx"), sl, bt, cu, dist, topk=cases.TOPK, rank=dr,
        dcp=cases.DCP, scale_cache=msa_fp4.with_row0(o[sn], row0), interpret=cfg.interpret, return_scores=True,
        decode_rows=cases.ROWS, init_blocks=cases.FROM["init_blocks"], local_blocks=cases.FROM["local_blocks"])
    sc = msa_fp4.pages_of(sc_v)
    t = q.shape[1]
    meta = prologue.StepMeta(seq_lens=sl, block_tables=bt, query_start_loc=cu, request_distribution=dist,
                             positions=jnp.zeros((t,), I32), dcp_rank=dr, cos_sin_cache=o["cos_sin"])
    plan = prologue.prologue(meta, T=t, cfg=prologue.PrologueCfg(kv_cache=kv, index_cache=idx))
    # The indexer's q rows as msa_indexer builds them (a re-trace of the same expression; the scores are the truth).
    qrows = jnp.pad(msa_fp4.rotate_queries(iq[:, None])[:, 0].astype(F32), ((0, plan.q_pad), (0, 0)))
    qr = msa_fp4.rotate_queries(q)
    att = msa_dcp_fused.fused_attend_and_merge(
        dr, qr, kv, scores, sl, bt, cu, msa_fp4.with_row0(sc, row0), o["hadamard"], axis=cases._attn_axis(cfg),
        dcp=cases.DCP, sm_scale=cases.D ** -0.5, topk=cases.TOPK, interpret=cfg.interpret, from_scores=cases.FROM)
    att = att.reshape(att.shape[0], -1)
    xa = cases.o_proj(att, w("wo"), w("so"))
    kw = {nm: w(nm) for nm in cases.KA_NAMES}
    qkv, res = cases.ka_served(xa, o["residual"], kw, (w("nw2"), w("wq"), w("sq")), cfg)
    return {"qkv": qkv, "residual": res, f"kv_{l:02d}": kv, f"idx_{l:02d}": idx, sn: sc, "q": q, "k": k, "v": v,
            "iq": iq, "ik": ik, "qrows": qrows, "scores": scores[:, 0], "attn": att, "xa": xa}


def _valid_scores(o, out):
    """Scores masked to each row's scored columns (col < this rank's local pages of the row's sequence); the rest
    of the [T, P] rows is never written by the indexer (uninitialized in both paths) and never read."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    t = out["scores"].shape[0]
    meta = prologue.StepMeta(seq_lens=o["seq_lens"], block_tables=o["block_tables"], query_start_loc=o["cu_q_lens"],
                             request_distribution=o["distribution"], positions=jnp.zeros((t,), I32),
                             dcp_rank=cases._dcp_rank(), cos_sin_cache=o["cos_sin"])
    plan = prologue.prologue(meta, T=t, cfg=prologue.PrologueCfg(kv_cache=out["kv_00"], index_cache=out["idx_00"]))
    n = jnp.where(plan.valid, plan.seq_pages[plan.seq_id], 0)
    keep = lax.broadcasted_iota(I32, out["scores"].shape, 1) < n[:, None]
    out["scores_valid"] = jnp.where(keep, out["scores"], 0.0)
    out["scores_ncols"] = n
    return out


def _dbg_case(t, cfg, name, fn):
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    base = cases.served_layer(t, cfg, layers=1)
    base.name, base.fn = name, lambda o: _valid_scores(o, fn(o))
    base.compare = tuple(base.compare) + ly.DEBUG_OUTPUTS + ("scores_valid", "scores_ncols")
    return base


def served_dbg(t, cfg):
    """Case factory (mb --arms ...layer_adapter:served_dbg): served L1 + intermediates."""
    return _dbg_case(t, cfg, "served_dbg", functools.partial(_served_dbg_fn, cfg))


def mkb_dbg(t, cfg):
    return _dbg_case(t, cfg, "mkb_dbg", lambda o: mkb_layer(o, cfg, debug=True))


def mkb_dbg_xp(t, cfg):
    return _dbg_case(t, cfg, "mkb_dbg_xp", lambda o: mkb_layer(o, cfg, iq_round=False, debug=True))


# ---- served sub-chains for the timing split (same operands as served_layer L1) ----

def _served_sub_fn(cfg, part, o):
    """part "attn": the served attention chain up to the o_proj partial (no Kernel A; residual += xa keeps it live).
    part "ka_zero": the served Kernel A (+ qkvn) on a zero o_proj partial (MKB probe with every attention stage
    removed feeds Kernel A the same zeros, so both route the same rows)."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    l = 0
    sn = cases._scale_name(cfg, l)
    w = lambda nm: o[f"{nm}_{l:02d}"]  # noqa: E731
    out = {k: o[k] for k in (f"kv_{l:02d}", f"idx_{l:02d}", sn)}
    if part == "attn":
        meta = (o["seq_lens"], o["block_tables"], o["cu_q_lens"], o["distribution"])
        att, out[f"kv_{l:02d}"], out[f"idx_{l:02d}"], out[sn] = cases.served_attention(
            o["qkv"], o["cos_sin"], w("qkt"), w("kv"), w("idx"), o[sn], 2 * (cfg.first_layer % 4), meta,
            o["hadamard"], cfg)
        xa = cases.o_proj(att, w("wo"), w("so"))
        out.update(qkv=o["qkv"], residual=o["residual"] + xa)
    else:
        kw = {nm: w(nm) for nm in cases.KA_NAMES}
        xa = jnp.zeros(o["residual"].shape, BF16)
        out["qkv"], out["residual"] = cases.ka_served(xa, o["residual"], kw, (w("nw2"), w("wq"), w("sq")), cfg)
    return out


def _sub_case(t, cfg, part):
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    base = cases.served_layer(t, cfg, layers=1)
    base.name, base.fn = f"served_{part}", functools.partial(_served_sub_fn, cfg, part)
    base.compare = ("qkv", "residual")
    return base


def served_attn(t, cfg):
    return _sub_case(t, cfg, "attn")


def served_ka_zero(t, cfg):
    return _sub_case(t, cfg, "ka_zero")

# ---- EP bitwise localization (WS5): served_ep_layer vs mkb_ep_layer with the stage intermediates ----

def _served_ep_dbg_fn(cfg, o):
    """cases.served_ep_layer with the stage intermediates (served attention chain as _served_dbg_fn, then ep_moe)."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    o2 = dict(o)
    for nm in cases.KA_NAMES:  # _served_dbg_fn's KA tail is replaced below; give it placeholders it will not use
        o2.setdefault(f"{nm}_00", None)
    orig = cases.ka_served
    cases.ka_served = lambda xa, res, kw, nxt, c: cases.ep_served(
        xa, res, {nm: o[f"{nm}_00"] for nm in cases.EP_NAMES}, nxt, c)
    try:
        return _served_dbg_fn(cfg, o2)
    finally:
        cases.ka_served = orig


def _ep_dbg_case(t, cfg, name, fn):
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    base = cases.served_ep_layer(t, cfg)
    base.name, base.fn = name, lambda o: _valid_scores(o, fn(o))
    base.compare = tuple(base.compare) + ("qkv", "residual") + ly.DEBUG_OUTPUTS + ("scores_valid", "scores_ncols")
    return base


def served_ep_dbg(t, cfg):
    return _ep_dbg_case(t, cfg, "served_ep_dbg", functools.partial(_served_ep_dbg_fn, cfg))


def mkb_ep_dbg(t, cfg):
    return _ep_dbg_case(t, cfg, "mkb_ep_dbg", lambda o: mkb_ep_layer(o, cfg, debug=True))


def served_ep_ref(ops: dict, cfg):
    """Drop-in (family ep_layer) truth for the EP MoE: served attention + o_proj, then Kernel A's own steps
    (mega_moe debug: normed rows, routing table, shared part, AR1 residual), the served EP routed composition per
    rank (ep_routed.served_reference), bf16(shared + routed), the rank-order f32 all-reduce, and the qkvn residual
    bf16(out + r1). qkv is not reproduced (zeros): compare 'residual'."""
    from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk
    from vllm_torchtpu.kernels.experimental.mkb import ep_routed as epr
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    from vllm_torchtpu.kernels.experimental.moe_tp_dense_fp4 import pack
    o = dict(ops)
    meta = (o["seq_lens"], o["block_tables"], o["cu_q_lens"], o["distribution"])
    sn = cases._scale_name(cfg, 0)
    att, o["kv_00"], o["idx_00"], o[sn] = cases.served_attention(
        o["qkv"], o["cos_sin"], o["qkt_00"], o["kv_00"], o["idx_00"], o[sn], 2 * (cfg.first_layer % 4), meta,
        o["hadamard"], cfg)
    xa = cases.o_proj(att, o["wo_00"], o["so_00"])
    w = {nm: o[f"{nm}_00"] for nm in cases.EP_NAMES}
    t, h, e = xa.shape[0], cfg.h, cfg.e
    fs = h // cfg.n // 2
    tw, ts = pack(jnp.zeros((e, h, 2 * fs), jnp.float4_e2m1fn), jnp.full((e, h // 128, 2 * fs), 0.01, F32),
                  jnp.zeros((e, fs, h), jnp.float4_e2m1fn), jnp.full((e, fs // 128, h), 0.01, F32))
    outs = jax.tree.leaves(mk.mega_moe(xa, o["residual"], w["norm_w"], w["gate_w"], w["bias"], w["sh_w1"],
                                       w["sh_s1"], w["sh_w2"], w["sh_s2"], tw, ts, None, None, n=cfg.n,
                                       rank_axis="x", router_prec="f32", wdma=True, debug=True,
                                       interpret=cfg.interpret))
    _, r1, xn, g, sh, _ = outs
    lane = lax.broadcasted_iota(I32, g.shape, 1)
    ids = jnp.sort(jnp.where(g != 0, lane, e), axis=1)[:, :4].astype(I32)
    wts = jnp.take_along_axis(g, ids, axis=1).astype(BF16)
    gm = epr.EpGeom(t=t, topk=4, h=h, f=cases.EP_F, num_experts=e, ep=cfg.n, local=cases.EP_LOCAL,
                    groups=cases.EP_G, num_moves=w["ep_rx_moves"].shape[0] // 2)
    rank = lax.axis_index("x")
    routed = epr.served_reference(ids, wts, xn[:t], w["ep_rx_moves"], (rank * cases.EP_G).astype(I32),
                                  w["ep_w13"], w["ep_s13"], w["ep_w2"], w["ep_s2"], g=gm, interpret=cfg.interpret)
    part = (sh[:t].astype(F32) + routed.astype(F32)).astype(BF16)
    allp = lax.all_gather(part, "x")  # [n, T, H], rank order
    acc = allp[0].astype(F32)
    for r in range(1, cfg.n):
        acc = acc + allp[r].astype(F32)
    out = acc.astype(BF16)
    res = (out.astype(F32) + r1[:t].astype(F32)).astype(BF16)
    ret = {"qkv": jnp.zeros_like(o["qkv"]), "residual": res}
    ret.update({k: o[k] for k in o if k.startswith(("kv_", "idx_", "scale_"))})
    return ret


def mkb_glue(t, cfg):
    """Case factory: the XLA side of mkb_layer only (WS2 prologue + operand reshapes / casts), no kernel."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    base = cases.served_layer(t, cfg, layers=1)
    base.name, base.fn = "mkb_glue", lambda o: mkb_layer(o, cfg, glue_only=True)
    base.compare = ("qkv", "residual")
    return base


def mkb_layer_pc(t, cfg):
    """Case factory: mkb_layer with the load-time operands (chain_adapter.precast_operands, L = 1)."""
    from vllm_torchtpu.kernels.experimental.mkb import chain_adapter
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    base = cases.served_layer(t, cfg, layers=1)
    base.operands = chain_adapter.precast_operands(base, cfg)
    base.name, base.fn = "mkb_layer_pc", lambda o: mkb_layer(o, cfg)
    return base
