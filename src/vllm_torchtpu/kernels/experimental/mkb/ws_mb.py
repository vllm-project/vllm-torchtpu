# SPDX-License-Identifier: Apache-2.0
"""c32 whole-step program (M1) microbench / bitwise cases: NL c32 decode layers (served ids from WS_FIRST, aligned to
the 4-layer scale-row cycle), each = split attention + o_proj + Kernel A / EP MoE block with qkvn.

  ws_seq     per layer two calls: c32_layer.c32_split_layer, then ep_layer.ep_moe(qkv_next=...): the reference
             (bits) and today's per-layer MK timing (2 entries per layer)
  ws_period  ws_period.ws_period_call: ONE call for all NL layers (fori_loop over NL / 4 periods of 4 layers)
Same Pool arrays: the period case's [L, ...] stacks are built from the per-layer operands, so both see the same bits.
Outputs (qkv of the layer after the last, residual, caches); qkv / residual carry into the next chained call.

  mb --arms vllm_torchtpu.kernels.experimental.mkb.ws_mb:ws_seq,vllm_torchtpu.kernels.experimental.mkb.ws_mb:ws_period \\
     --pairs ws_seq:ws_period --tokens 32,64
  ws_seq_ka / ws_period_ka  the mixed layout (c16 lean: Kernel A layers, then EP layers): the first WS_KA layers
             (default NL - NL // 4 - 2: the KA -> EP switch inside a period, as served 25 -> 26) run Kernel A's own
             TP-dense experts (ws_ka.ka_moe per layer; ws_period_call(ka=KaSeg) in the program), the rest EP
  ws_period_kall_c4 / ws_seq_kall_c4  the hybrid: ws_period_call(attn="c4") (every layer layer.layers_call's c4
             attention + Kernel A with its TP-dense experts, one program) and its per-layer reference (layers_call
             attention-only, then ws_kall's ws_ka.ka_moe). Their factories set C4_ATTN_ENV (the fused / indexer decode
             options of the c4 attention, read at trace time) for the process: run them in their own process.
Env: WS_NL (layers, default 4), WS_FIRST (served id of layer 0, default 4; must be % 4 == 0), WS_AR ("form" = the
served Kernel A AR form per T via c32b_mb.ka_form, default; "flat"), WS_SERVED_PLACEMENT (default "1": served rx2
moves + trace routing bias per served layer, c32b_mb.ep32_operands; "0" = the old synthetic moves / bias).
"""

import dataclasses
import functools
import os

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from vllm_torchtpu.kernels.experimental.mkb import c32_attn as M  # noqa: I001  (applies the c32 env first)
from vllm_torchtpu.kernels.experimental.mkb import c32b_mb as B
from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
NL = int(os.environ.get("WS_NL", "4"))
SPLIT = int(os.environ.get("WS_SPLIT", "1"))
# WS_ALIAS=1: the period programs alias kv / idx / sc in -> out on TPU too (default: unaliased, HBM-constrained
# read-only operands written through in-kernel). A/B for a carried-cache copy in the chain when SPLIT > 1.
ALIAS = os.environ.get("WS_ALIAS", "0") == "1"
HOOK = None  # D2-MK: callable(k, o) -> ws_period.WsHook | None (set by the bench driver)
FIRST = int(os.environ.get("WS_FIRST", "4"))
AR = os.environ.get("WS_AR", "form")
# EP stream weight slots per T (a DMA pipeline depth: same bits). One program holds the attention persist + the Kernel A
# scope: T64 with the served 3 is 5.4 MiB over VMEM (AOT 12-15); WS_SLOTS="64:3" overrides.
SLOTS = {}  # 3 everywhere: T96 fits with qkvn_late + borrow + scoped scores + shared xa + bf16 gate (AOT 12-16)
SLOTS.update({int(a): int(b) for a, b in (kv.split(":") for kv in os.environ.get("WS_SLOTS", "").split(",") if kv)})

KA_N = os.environ.get("WS_KA", "")  # mixed cases: KA layers first ("" = the default above)
KA_FS = int(os.environ.get("WS_KA_FS", "384"))  # TP-dense expert slice (served c16: 384; tw [E, H + H / 2 fs * fs, 2 fs])


def n_ka(nl):
    return int(KA_N) if KA_N else max(1, nl - nl // 4 - 2)


# per-layer operand families (name prefix -> stacked name)
ATT = ("qkt", "wo", "so", "kv", "idx")
EPF = ("norm_w", "bias", "sh_s1", "sh_s2", "gate_w", "sh_w1", "sh_w2", "ep_w13", "ep_s13", "ep_w2", "ep_s2",
       "ep_rx_moves")
NXT = ("nxt_nw2", "nxt_wq", "nxt_sq")


def _ren(o, l):
    assert o.name.endswith("_00"), o.name
    return dataclasses.replace(o, name=f"{o.name[:-3]}_{l:02d}")


TP_F = 384  # TP-only expert slice per rank (F 3072 / 8)


def tp_operands(cfg, t=None, l=0):
    """Kernel A's block operands (as ep32, same router bias) + the TP-only expert slices of one layer (ws_moe_tp
    layout, wide w13)."""
    h, e, f = cfg.h, B.E32, TP_F
    ops = [o for o in B.ep32_operands(cfg, t, l) if not o.name.startswith("ep_")]
    ops += [C.Operand("tw1_00", (e, 2 * f, h), C.FP4, True, C.normal(2.0), weight=True),
            C.Operand("ts1_00", (e, 2 * f // 128, 1, h), F32, True, C.uniform(0.002, 0.008), weight=True),
            C.Operand("tw2_00", (e, f, h), C.FP4, True, C.normal(2.0), weight=True),
            C.Operand("ts2_00", (e, f // 128, 1, h), F32, True, C.uniform(0.002, 0.008), weight=True)]
    return ops


def ka_operands(cfg, t=None, l=0):
    """A KA layer's MoE block operands: Kernel A's small / router / shared ones as ep32 (same router bias source, so
    the mixed program's shared stacks hold both kinds; the f32 gate is read as bf16(gate), the c16 gate_bf16 router) + the TP-dense
    expert records tw [E, rows, 2 fs] fp4 / ts [E, srows, 2 fs] f32 (moe_tp_dense_fp4.pack layout)."""
    h, e, fs = cfg.h, B.E32, KA_FS
    rows, srows = h + (h // (2 * fs)) * fs, h // 128 + (h // (2 * fs)) * (fs // 128)
    ops = [o for o in B.ep32_operands(cfg, t, l) if not o.name.startswith("ep_")]
    ops += [C.Operand("tw_00", (e, rows, 2 * fs), C.FP4, True, C.normal(2.0), weight=True),
            C.Operand("ts_00", (e, srows, 2 * fs), F32, True, C.uniform(0.002, 0.008), weight=True)]
    return ops


def _layer_ops(t, cfg, base_ops, l, moe="ep"):
    """Layer l's per-layer operands (attention + MoE block + its qkvn weights)."""
    nq = (M.HQ + 4) * M.D
    att = [_ren(o, l) for o in base_ops if o.name in ("qkt_00", "wo_00", "so_00", "kv_00", "idx_00")]
    src = {"tp": tp_operands, "ka": ka_operands}.get(moe, B.ep32_operands)
    ep = [_ren(o, l) for o in src(cfg, t, l)]
    nxt = [C.Operand(f"nxt_nw2_{l:02d}", (cfg.h,), F32, False, C.normal(0.1, 1.0)),
           C.Operand(f"nxt_wq_{l:02d}", (cfg.h, nq), C.E4M3, True, C.normal(64.0), weight=True),
           C.Operand(f"nxt_sq_{l:02d}", (nq,), F32, True, C.const(2.0 ** -12))]
    return att + ep + nxt


def _moe_of(moe, l, nl):
    if moe == "kall":
        return "ka"
    return ("ka" if l < n_ka(nl) else "ep") if moe == "mix" else moe


def nka_of(moe, nl):
    """KA layers of a program: every layer under "kall" (the ws-c4 form), the first n_ka under "mix"."""
    return nl if moe == "kall" else n_ka(nl)


def _operands(t, cfg, nl, stacked, moe="ep"):
    base, pages = M._operands(t, cfg)
    per = [_layer_ops(t, cfg, base, l, _moe_of(moe, l, nl)) for l in range(nl)]
    shared = [o for o in base if o.name not in ("qkt_00", "wo_00", "so_00", "kv_00", "idx_00")]
    if not stacked:
        ops = shared + [o for p in per for o in p]
        # the KA layers' bf16 router copy, cast at load time (served: mkb_layout's bf16 gate copy)
        ops += [_gate_bf16(f"gate_bf16_{l:02d}", (o,)) for l, p in enumerate(per) if _moe_of(moe, l, nl) == "ka"
                for o in p if o.name == f"gate_w_{l:02d}"]
        return ops, pages
    sn = C._scale_name(cfg, 0)
    ops = [o for o in shared if o.name != sn]
    (sco,) = [o for o in shared if o.name == sn]
    # one scale row per 4 layers (the program reads row kv_row // 4): a 1-row stack made period >= 1 read / write past
    # the stack (no bounds checks) -> garbage, NaN and slice failures at WS_NL >= 8
    nsc = -(-nl // 4)
    ops.append(C.Operand(f"{sn}_stk", (nsc, *sco.shape), sco.dtype, sco.sharded, None, stacked=True,
                         stack=(sco,) * nsc, donate=True))
    # one stack per family over the layers that have it (mixed: tw / ts over the KA layers, ep_* over the EP layers,
    # the rest over all)
    fams = {}
    for p in per:
        for b in p:
            fams.setdefault(b.name[:-3], []).append(b)
    for fam, bs in fams.items():
        b = bs[0]
        ops.append(C.Operand(f"{fam}_stk", (len(bs), *b.shape), b.dtype, b.sharded, None, weight=b.weight,
                             stacked=True, stack=tuple(bs), donate=b.donate))
    if moe == "kall":  # no EP layer: one-row EP stand-ins (the program's EP body is not traced; ep_stage reads shapes)
        for o in B.ep32_operands(cfg, t, 0):
            if o.name.startswith("ep_"):
                b = _ren(o, 0)
                ops.append(C.Operand(f"{b.name[:-3]}_stk", (1, *b.shape), b.dtype, b.sharded, None, weight=b.weight,
                                     stacked=True, stack=(b,), donate=b.donate))
    if gate_bf16_on(moe):
        ops.append(_gate_bf16("gate_bf16_stk", tuple(fams["gate_w"])))
    if R3_PRE:  # the program's [L, 1, N] f32 small stacks, built at load time (served TPU_MINIMAX_M3_MK_WS_R3_STACKS)
        for fam in R3_FAMS:
            bs = tuple(fams[fam])
            ops.append(C.Operand(f"{fam}_r3", (len(bs), 1, int(np.prod(bs[0].shape))), F32, bs[0].sharded,
                                 weight=True, stacked=True,
                                 derive=(lambda *xs: jnp.stack([x.reshape(1, -1).astype(F32) for x in xs]), bs)))
    return ops, pages


# WS_R3_PRE=1: the small per-layer stacks the program reads as [L, 1, N] f32 rows come in that form (load-time cast +
# reshape) instead of a per-call bf16 [L, N] {T(8,128)} -> f32 [L, 1, N] {T(1,128)} relayout (~19 us/step at NL 56)
R3_PRE = os.environ.get("WS_R3_PRE", "0") == "1"
R3_FAMS = ("norm_w", "bias", "sh_s1", "sh_s2", "so", "nxt_nw2", "nxt_sq")


def gate_bf16_on(moe):
    """The router reads bf16(gate) (router_prec bf16): mixed programs always, EP ones under WS_GATE_BF16 (default)."""
    return moe in ("mix", "kall") or (moe == "ep" and os.environ.get("WS_GATE_BF16", "1") == "1")


def _gate_bf16(name, srcs):
    """bf16 copy of the f32 router weights (one layer, or the [L, E, H] stack of srcs), built by the pool at load
    time like the served bf16 gate stack, so the timed program carries no per-call f32 -> bf16 convert."""
    s0 = srcs[0]
    if len(srcs) == 1 and not name.endswith("_stk"):
        return C.Operand(name, s0.shape, BF16, s0.sharded, weight=True, derive=(lambda x: x.astype(BF16), srcs))
    return C.Operand(name, (len(srcs), *s0.shape), BF16, s0.sharded, weight=True, stacked=True,
                     derive=(lambda *xs: jnp.stack([x.astype(BF16) for x in xs]), srcs))


def _form(t, cfg):
    return B.ka_form(t, cfg) if AR == "form" and not cfg.interpret else ("flat", None)


def _ep_kw(t):
    return dict(num_experts=B.E32, local=B.LOCAL32, groups=B.G32, refine=1, skip_padded=True,
                slots=SLOTS.get(t, 3), chunk=min(1536, B.F_EP))


# The c4 attention's decode env (c4_chain.C4_ENV's fused / indexer items), set by the attn="c4" factories over the
# c32 env c32_attn applied. Only these two: c4_chain.apply_env would also unset WRITE_RUNS_IN_KERNEL_MAX_TOKENS (the
# prologue's write form) and set the MEGA / TP-dense routing items; the c32 o_proj env stays (ws needs an in-kernel
# o_proj form).
C4_ATTN_ENV = {
    "TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT": "rows+mt+pk+rp+et+rls+one+pv1+g32",
    "TPU_MINIMAX_M3_INDEXER_DECODE_OPT": "noclamp+defer+lanes+ds+spread+pages256+even",
}


def c4_attn_env():
    """Set C4_ATTN_ENV for this process (the kernels read it at trace time)."""
    os.environ.update(C4_ATTN_ENV)


def _plan_c4(o, cfg, kv, idx):
    """ws_period.C4Plan + (meta, me, s_table, geom) as B._plan returns them (B._plan's c32 prologue refuses the c4
    fused env)."""
    from vllm_torchtpu.kernels.experimental.mkb import c32_layer, layer_adapter as la, ws_period
    qkv = o["qkv"]
    t = qkv.shape[0]
    sl, bt, cu, dist = o["seq_lens"], o["block_tables"], o["cu_q_lens"], o["distribution"]
    me = lax.axis_index("x").astype(I32).reshape(1)
    plan = ws_period.c4_plan(sl, bt, cu, dist, C._dcp_rank(), kv, idx, t=t, dcp=M.DCP, topk=M.TOPK,
                             decode_rows=C.ROWS, from_scores=C.FROM)
    s_table = o["s_table"] if "s_table" in o else la._s_table(cfg.interpret)
    geom = c32_layer.C32Geom(t=t, h=cfg.h, nq_heads=M.HQ, d=M.D, rotary=o["cos_sin"].shape[1], nq=qkv.shape[1],
                             n=cfg.n, dcp=M.DCP, topk=M.TOPK, oproj_at=cfg.oproj_at)
    return plan, (sl, bt, cu), me, s_table, geom


def c4_attn_layer(plan, meta, qkv, res, cos_sin, qk_tab, kv, idx, sc, o_w, o_s, s_table, me, *, row0, geom,
                  interpret):
    """One layer's c4 attention + o_proj as its own call (the per-layer reference of ws_period_call(attn="c4")):
    layer.layers_call(moe=ATTN) on the C4Plan, with the ws program's o_proj row scale. o_s f32 [1, H]. Returns
    (xa [T, H], kv, idx, sc); interpret: the caches aliased in -> out."""
    from vllm_torchtpu.kernels.experimental.mkb import attn_stage, c32_layer, indexer_loop, layer as ly, oproj_stage
    from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4
    from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as qnr
    g = geom
    t, d, hl = g.t, g.d, g.nq_heads
    sl, bt, cu = meta
    pps = bt.shape[0] // sl.shape[0]
    wp = c32_layer.write_parts(kv, idx, sc, row0, ly.write_rows(t), d, plan.max_runs)
    fp, _ = ly.fused_parts_for(plan.dcp_rank, kv, msa_fp4.with_row0(sc, row0), sl, bt, cu, None, t=t, hq=hl, d=d,
                               axis=attn_stage.dcp_partner("x"), sm_scale=d ** -0.5, topk=g.topk,
                               from_scores=plan.from_scores, cands=False, interpret=interpret, dcp=g.dcp)
    isc, idx_opts = indexer_loop.stage_config(idx.shape, idx.dtype, plan.table.shape, plan.table.dtype,
                                              plan.pages_per_step)
    oscale = oproj_stage.kernel_scale(oproj_stage.served_oproj_form(t, hl * d, g.h))
    lg = ly.LayerGeom(t=t, h=g.h, nq_heads=hl, d=d, rotary=g.rotary, nq=qkv.shape[1], eps=g.eps, q_pad=plan.q_pad,
                      max_tiles=plan.max_tiles, pages_per_seq=pps, max_runs=plan.max_runs, idx_opts=idx_opts,
                      oproj_scale=oscale)
    caches = (kv, idx, sc)
    call = ly.layers_call(lg, 1, write_parts=[wp], fused_parts=[fp], ka_parts=None, idx_scratch=isc,
                          interpret=interpret, me=me if interpret else None, moe=ly.ATTN,
                          alias_caches=tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in caches) if interpret
                          else ())
    partner, factors = (jnp.asarray(m, BF16) for m in qnr._rope_matrices(d, g.rotary))
    lead = (me.reshape(1).astype(I32),) if interpret else ()
    shared = dict(qkv=qkv, res=res, cos_sin=cos_sin, partner=partner, factors=factors, table=plan.table,
                  words=plan.words, pos=plan.attn_pos, mask=jnp.ones((t, 1), F32), s_table=s_table)
    per = dict(qk_tab=qk_tab.astype(F32), kv=kv, idx=idx, sc=sc, o_w=o_w, o_s=o_s)
    out = call(*lead, *plan.runs, plan.work, plan.tile_info, plan.seq_pages, plan.nwork, plan.col, plan.sp,
               jnp.zeros((1,), I32), *[shared[n] for n in ly.SHARED], *[per[n] for n in ly.ATTN_PER_LAYER])
    if interpret:
        return out[0], *out[2:5]
    return out[0], kv, idx, sc


def ws_seq_fn(o, cfg, nl, moe="ep", attn="c32split"):
    from vllm_torchtpu.kernels.experimental.mkb import c32_layer, ep_layer, ws_tp_tail
    sn = C._scale_name(cfg, 0)
    if attn == "c4":
        plan, meta, me, s_table, geom = _plan_c4(o, cfg, o["kv_00"], o["idx_00"])
    else:
        plan, meta, me, s_table, geom, _ = B._plan({**o, "kv_00": o["kv_00"], "idx_00": o["idx_00"]}, cfg)
    t = o["qkv"].shape[0]
    ar, tab = _form(t, cfg)
    alias = cfg.interpret
    qkv, res, sc = o["qkv"], o["residual"], o[sn]
    from vllm_torchtpu.kernels.experimental.mkb import ws_period
    # TPU_MKB_WS_VALID_MASK (a padded step): Kernel A's row mask = the step's real rows, as the program's
    valid = o["cu_q_lens"][-1] if ws_period.valid_mask_on() else None
    kvs, idxs = [], []
    for l in range(nl):
        w = lambda nm: o[f"{nm}_{l:02d}"]  # noqa: E731
        if attn == "c4":
            xa, kv, idx, sc = c4_attn_layer(
                plan, meta, qkv, res, o["cos_sin"], w("qkt"), w("kv"), w("idx"), sc, w("wo"),
                w("so").reshape(1, -1).astype(F32), s_table, me, row0=M._row0(cfg, l), geom=geom,
                interpret=cfg.interpret)
        else:
            xa, kv, idx, sc = c32_layer.c32_split_layer(
                plan, meta, qkv, o["cos_sin"], w("qkt"), w("kv"), w("idx"), sc, w("wo"),
                w("so").reshape(1, -1).astype(F32), s_table, me, row0=M._row0(cfg, l), geom=geom,
                interpret=cfg.interpret, alias_caches=alias)
        nxt = (w("nxt_nw2"), w("nxt_wq"), w("nxt_sq"))
        if _moe_of(moe, l, nl) == "ka":  # the MODE=full KA layer's MoE block (Kernel A, TP-dense, qkvn)
            from vllm_torchtpu.kernels.experimental.mkb import ws_ka
            qkv, res = ws_ka.ka_moe(
                xa, res, w("norm_w"), w("gate_bf16"), w("bias"), w("sh_w1"), w("sh_s1"), w("sh_w2"),
                w("sh_s2"), w("tw")[None], w("ts")[None], jnp.zeros((), I32), n=cfg.n, rank_axis="x", qkv_next=nxt,
                ar=ar, ar_tab=tab, interpret=cfg.interpret, valid=valid)
        elif moe == "tp":
            qkv, res = ws_tp_tail.tp_moe(
                xa, res, w("norm_w"), w("gate_w"), w("bias"), w("sh_w1"), w("sh_s1"), w("sh_w2"), w("sh_s2"),
                w("tw1")[None], w("ts1")[None], w("tw2")[None], w("ts2")[None], jnp.zeros((), I32), n=cfg.n,
                rank_axis="x", qkv_next=nxt, ar=ar, ar_tab=tab, interpret=cfg.interpret)
        else:
            qkv, res = ep_layer.ep_moe(
                xa, res, w("norm_w"), w("gate_w"), w("bias"), w("sh_w1"), w("sh_s1"), w("sh_w2"), w("sh_s2"),
                w("ep_w13")[None], w("ep_s13")[None], w("ep_w2")[None], w("ep_s2")[None], w("ep_rx_moves"),
                jnp.zeros((), I32), n=cfg.n, rank_axis="x", qkv_next=nxt, ar=ar, ar_tab=tab,
                interpret=cfg.interpret, valid=valid, **_ep_kw(t))
        kvs.append(kv)
        idxs.append(idx)
    out = {"qkv": qkv, "residual": res, sn: sc}
    out.update({f"kv_{l:02d}": kvs[l] for l in range(nl)})
    out.update({f"idx_{l:02d}": idxs[l] for l in range(nl)})
    if not alias:
        out = dict(zip(out, lax.optimization_barrier(tuple(out.values()))))
    return out


def ws_period_fn(o, cfg, nl, moe="ep", bskip=None, pre=None, attn="c32split"):
    from vllm_torchtpu.kernels.experimental.mkb import ep_layer, ws_period, ws_tp_tail
    sn = C._scale_name(cfg, 0)
    kv, idx, sc = o["kv_stk"], o["idx_stk"], o[f"{sn}_stk"]
    if attn == "c4":
        plan, meta, me, s_table, geom = _plan_c4(o, cfg, kv[0], idx[0])
    else:
        plan, meta, me, s_table, geom, _ = B._plan({**o, "kv_00": kv[0], "idx_00": idx[0], sn: sc[0]}, cfg)
    t, h = o["residual"].shape
    nq = o["qkv"].shape[1]
    ar, tab = _form(t, cfg)
    form = None if ar in (None, "flat") else (ar[5:] if ar.startswith("hier_") else ar)
    # the router reads bf16(gate) (router_prec bf16): a bf16 stack is the same bits, half the Kernel A VMEM
    gate = o["gate_bf16_stk"] if gate_bf16_on(moe) else o["gate_w_stk"]
    r = lambda nm, n: o[f"{nm}_r3"] if f"{nm}_r3" in o else o[f"{nm}_stk"].reshape(nl, 1, n).astype(F32)  # noqa: E731
    small = dict(nw=r("norm_w", h), bias=r("bias", gate.shape[1]), s1=r("sh_s1", o["sh_s1_stk"].shape[1]),
                 s2=r("sh_s2", h), gate=gate, w1s=o["sh_w1_stk"], w2s=o["sh_w2_stk"])
    if moe == "tp":
        ep = ws_tp_tail.tp_stage(n=cfg.n, t=t, h=h, e=gate.shape[1], is2=o["sh_w1_stk"].shape[2],
                                 f=o["tw2_stk"].shape[2], rank_axis="x", nq=nq, gate_dtype=gate.dtype,
                                 sw_dtype=o["sh_w1_stk"].dtype, hier=form, interpret=cfg.interpret)
        ep_ops = dict(small, tw1=o["tw1_stk"], ts1=o["ts1_stk"], tw2=o["tw2_stk"], ts2=o["ts2_stk"])
    else:
        ep = _ep_stage(o, cfg, t, h, nq, gate, form)
        ep_ops = dict(small, w13=o["ep_w13_stk"], s13=o["ep_s13_stk"], w2=o["ep_w2_stk"], s2e=o["ep_s2_stk"],
                      moves=o["ep_rx_moves_stk"])
    ka = ka_ops = None
    offs = ()
    if moe in ("mix", "kall"):  # layers [0, nka) Kernel A (tw / ts rows = lay), the rest EP (rows = lay - nka)
        from vllm_torchtpu.kernels.experimental.mkb import ws_ka
        nka = nka_of(moe, nl)
        tw, ts = o["tw_stk"], o["ts_stk"]
        ka = ws_ka.ka_stage(n=cfg.n, t=t, h=h, e=gate.shape[1], is2=o["sh_w1_stk"].shape[2], rows=tw.shape[2],
                            srows=ts.shape[2], f2=tw.shape[3], lo=0, hi=nka, rank_axis="x", nq=nq,
                            gate_dtype=gate.dtype, w_dtype=tw.dtype, sw_dtype=o["sh_w1_stk"].dtype, hier=form,
                            interpret=cfg.interpret)
        ka_ops = dict(tw=tw, ts=ts)
        offs = tuple((k, -nka, 1, None) for k in ("w13", "s13", "w2", "s2e", "moves"))
    return _period_call(o, cfg, nl, sn, kv, idx, sc, plan, meta, me, s_table, geom, ep, ep_ops, tab, r, h, nq, bskip,
                        pre, ka=ka, ka_ops=ka_ops, offs=offs, attn=attn)


def _ep_stage(o, cfg, t, h, nq, gate, form):
    from vllm_torchtpu.kernels.experimental.mkb import ep_layer, ws_period
    return ep_layer.ep_stage(n=cfg.n, t=t, h=h, f=o["ep_w2_stk"].shape[2], e=gate.shape[1],
                           is2=o["sh_w1_stk"].shape[2], num_experts=B.E32, local=B.LOCAL32, groups=B.G32,
                           num_moves=o["ep_rx_moves_stk"].shape[1] // 2, rank_axis="x", gate_dtype=gate.dtype,
                           sw_dtype=o["sh_w1_stk"].dtype, nq=nq, scale_pairs=o["ep_s13_stk"].dtype == I32,
                           refine=1, skip_padded=True, slots=SLOTS.get(t, 3), chunk=min(1536, B.F_EP), hier=form,
                           interpret=cfg.interpret, qkvn_late=True, max_bucket=ws_period.STREAM_MAX_BUCKET)


def _period_call(o, cfg, nl, sn, kv, idx, sc, plan, meta, me, s_table, geom, ep, ep_ops, tab, r, h, nq, bskip=None,
                 pre=None, ka=None, ka_ops=None, offs=(), attn="c32split"):
    from vllm_torchtpu.kernels.experimental.mkb import ws_period
    nxt_ops = dict(nw2=r("nxt_nw2", h), wq=o["nxt_wq_stk"], sq=r("nxt_sq", nq))
    # WS_SPLIT=K (D2-MK mb0): the step as K sequential programs of nl / K layers (Period.base offsets), qkv / residual
    # carried between them; HOOK(k, o) -> ws_period.WsHook | None threads extra work through program k.
    k_n = SPLIT
    assert (nl // 4) % k_n == 0, (nl, k_n)
    per = nl // 4 // k_n
    qkv, res = o["qkv"], o["residual"]
    extra = {}
    for k in range(k_n):
        period = ws_period.Period(nl=4, n=per, rows0=tuple(M._row0(cfg, j) for j in range(4)), base=4 * per * k,
                                  offs=offs)
        got = ws_period.ws_period_call(
            plan, meta, qkv, res, o["cos_sin"], o["qkt_stk"], kv, idx, sc, o["wo_stk"],
            r("so", h), s_table, me, ep_ops, nxt_ops, period=period, geom=geom, ep=ep, ar_tab=tab,
            interpret=cfg.interpret, alias_caches=cfg.interpret or ALIAS, ka_barrier_skip=bskip, ka_pre=pre,
            hook=HOOK(k, o) if HOOK is not None else None, attn=attn, **kseg(ka, ka_ops, period))
        qkv, res, kv, idx, sc = got[:5]
        extra.update({f"hook{k}_{i}": x for i, x in enumerate(got[5:])})
    out = {"qkv": qkv, "residual": res, "kv_stk": kv, "idx_stk": idx, f"{sn}_stk": sc, **extra}
    if not cfg.interpret:
        out = dict(zip(out, lax.optimization_barrier(tuple(out.values()))))
    return out


def kseg(ka, ka_ops, period):
    """ws_period_call's KA segment kwargs for one program of the split: its share of [ka.lo, ka.hi) (none: {})."""
    if ka is None:
        return {}
    lo, hi = max(ka.lo, period.base), min(ka.hi, period.base + period.layers)
    if lo >= hi:
        return {}
    return dict(ka=dataclasses.replace(ka, lo=lo, hi=hi), ka_ops=ka_ops)


def _cfg(cfg):
    assert FIRST % 4 == 0 and NL % 4 == 0, (FIRST, NL)
    return dataclasses.replace(cfg, first_layer=FIRST)


def ws_seq(t, cfg, nl=None, moe="ep", attn="c32split", name=None):
    cfg, nl = _cfg(cfg), nl or NL
    ops, pages = _operands(t, cfg, nl, stacked=False, moe=moe)
    sn = C._scale_name(cfg, 0)
    outs = ("qkv", "residual", sn, *[f"kv_{l:02d}" for l in range(nl)], *[f"idx_{l:02d}" for l in range(nl)])
    carry = {k: k for k in outs}
    return C.Case(name or ("ws_seq" + {"tp": "_tp", "mix": "_ka", "kall": "_kall"}.get(moe, "")), t, cfg, ops,
                  functools.partial(ws_seq_fn, cfg=cfg, nl=nl, moe=moe, attn=attn), outs, carry,
                  compare=("qkv", "residual"), family="ws", meta=dict(pages=pages, layers=nl))


def ws_period(t, cfg, nl=None, moe="ep", bskip=None, pre=None, name=None, attn="c32split"):
    cfg, nl = _cfg(cfg), nl or NL
    ops, pages = _operands(t, cfg, nl, stacked=True, moe=moe)
    sn = C._scale_name(cfg, 0)
    outs = ("qkv", "residual", "kv_stk", "idx_stk", f"{sn}_stk")
    carry = {k: k for k in outs}
    return C.Case(name or ("ws_period" + {"tp": "_tp", "mix": "_ka", "kall": "_kall"}.get(moe, "") + ("_pre" if pre else "")), t, cfg, ops,
                  functools.partial(ws_period_fn, cfg=cfg, nl=nl, moe=moe, bskip=bskip, pre=pre, attn=attn), outs,
                  carry,
                  compare=("qkv", "residual"), family="ws", meta=dict(pages=pages, layers=nl))


def ws_seq_tp(t, cfg, nl=None):
    return ws_seq(t, cfg, nl, moe="tp")


def ws_period_tp(t, cfg, nl=None):
    return ws_period(t, cfg, nl, moe="tp")


def ws_period_tp_bs(t, cfg, nl=None):
    """ws_period_tp with Kernel A's entry barrier only in the first layer (persistent AR scratch)."""
    return ws_period(t, cfg, nl, moe="tp", bskip=True, name="ws_period_tp_bs")


def ws_period_tp_pre(t, cfg, nl=None):
    """ws_period_tp with WS_KA_PRE (Kernel A small operands DMA'd at layer entry, under attention)."""
    return ws_period(t, cfg, nl, moe="tp", pre=True)


def ws_period_tp_opt(t, cfg, nl=None):
    """ws_period_tp with the KA barrier skip + WS_KA_PRE (the current best period body)."""
    return ws_period(t, cfg, nl, moe="tp", bskip=True, pre=True, name="ws_period_tp_opt")


def ws_period_ep_opt(t, cfg, nl=None):
    """EP tail (Kernel A + EP routed) with the KA barrier skip + WS_KA_PRE (c32 ws MoE after the dual pivot)."""
    return ws_period(t, cfg, nl, moe="ep", bskip=True, pre=True, name="ws_period_ep_opt")


def ws_seq_ka(t, cfg, nl=None):
    """Mixed layout reference: per layer c32_split_layer, then Kernel A (the first n_ka layers, ws_ka.ka_moe) or the
    EP block (ep_layer.ep_moe)."""
    return ws_seq(t, cfg, nl, moe="mix")


def ws_period_ka(t, cfg, nl=None):
    """Mixed layout, one program: ws_period_call(ka=KaSeg) (the KA segment's MoE block is Kernel A's own TP-dense
    experts, the rest EP)."""
    return ws_period(t, cfg, nl, moe="mix")


def ws_period_ka_opt(t, cfg, nl=None):
    """ws_period_ka with the KA barrier skip + WS_KA_PRE (the served ws body options)."""
    return ws_period(t, cfg, nl, moe="mix", bskip=True, pre=True, name="ws_period_ka_opt")


def ws_period_kall_opt(t, cfg, nl=None):
    """The ws-c4 form: every program layer Kernel A with its TP-dense experts (no EP layer, no EP restack), the served
    ws body options (KA barrier skip + WS_KA_PRE)."""
    return ws_period(t, cfg, nl, moe="kall", bskip=True, pre=True, name="ws_period_kall_opt")


def ws_seq_kall(t, cfg, nl=None):
    """Reference of ws_period_kall_opt: per layer c32_split_layer, then Kernel A (ws_ka.ka_moe)."""
    return ws_seq(t, cfg, nl, moe="kall")


def ws_period_kall_c4(t, cfg, nl=None):
    """The hybrid: ws_period_kall_opt's program (every layer Kernel A + its TP-dense experts, WS_KA_PRE) with the c4
    attention form (ws_period_call(attn="c4")); Kernel A keeps its per-layer barrier round (no bskip under c4). Sets
    C4_ATTN_ENV for the process."""
    c4_attn_env()
    return ws_period(t, cfg, nl, moe="kall", bskip=False, pre=True, name="ws_period_kall_c4", attn="c4")


def ws_seq_kall_c4(t, cfg, nl=None):
    """Reference of ws_period_kall_c4: per layer the c4 attention (c4_attn_layer: layers_call attention-only), then
    Kernel A (ws_ka.ka_moe). Sets C4_ATTN_ENV for the process."""
    c4_attn_env()
    return ws_seq(t, cfg, nl, moe="kall", attn="c4", name="ws_seq_kall_c4")


def ws_period_ep_c4(t, cfg, nl=None):
    """The hybrid on the served c16 / c32 MoE form: ws_period_ep_opt's program (Kernel A + EP routed on every layer,
    WS_KA_PRE) with the c4 attention form (ws_period_call(attn="c4")); Kernel A keeps its per-layer barrier round (no
    bskip under c4). Needs no TP-dense stacks. Sets C4_ATTN_ENV for the process."""
    c4_attn_env()
    return ws_period(t, cfg, nl, moe="ep", bskip=False, pre=True, name="ws_period_ep_c4", attn="c4")


def ws_seq_ep_c4(t, cfg, nl=None):
    """Reference of ws_period_ep_c4: per layer the c4 attention (layers_call attention-only), then the EP block
    (ep_layer.ep_moe). Sets C4_ATTN_ENV for the process."""
    c4_attn_env()
    return ws_seq(t, cfg, nl, moe="ep", attn="c4", name="ws_seq_ep_c4")


def _negctl_fn(ops, inner):
    """inner on the operands with residual row T - 1 scaled by 1 + 2^-6 (a pair that must differ)."""
    ops = dict(ops)
    r = ops["residual"]
    ops["residual"] = r.at[-1].set((r[-1].astype(F32) * (1.0 + 2.0 ** -6)).astype(r.dtype))
    return inner(ops)


def ws_period_kall_c4_sb(t, cfg, nl=None):
    """ws_period_kall_c4 with Kernel A's round split (signal at layer entry, wait at Kernel A entry; MKB_WS_KA_SPLITBAR).
    Must equal ws_seq_kall_c4 bitwise. Stress: TPU_MKB_WS_ATT_JITTER + TPU_MKB_WS_KA_NEGCTL (the late reader must fire)."""
    c4_attn_env()
    return ws_period(t, cfg, nl, moe="kall", bskip="split", pre=True, name="ws_period_kall_c4_sb", attn="c4")


def ws_period_ep_c4_sb(t, cfg, nl=None):
    """ws_period_ep_c4 with Kernel A's round split (MKB_WS_KA_SPLITBAR). Must equal ws_seq_ep_c4 bitwise."""
    c4_attn_env()
    return ws_period(t, cfg, nl, moe="ep", bskip="split", pre=True, name="ws_period_ep_c4_sb", attn="c4")


def ws_period_kall_c4_negctl(t, cfg, nl=None):
    """ws_period_kall_c4 with one residual row perturbed: ws_seq_kall_c4:ws_period_kall_c4_negctl must differ."""
    c = ws_period_kall_c4(t, cfg, nl)
    c.name = "ws_period_kall_c4_negctl"
    c.fn = functools.partial(_negctl_fn, inner=c.fn)
    return c


def ws_period_ep_c4_negctl(t, cfg, nl=None):
    """ws_period_ep_c4 with one residual row perturbed: ws_seq_ep_c4:ws_period_ep_c4_negctl must differ."""
    c = ws_period_ep_c4(t, cfg, nl)
    c.name = "ws_period_ep_c4_negctl"
    c.fn = functools.partial(_negctl_fn, inner=c.fn)
    return c
