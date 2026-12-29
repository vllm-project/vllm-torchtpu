# SPDX-License-Identifier: Apache-2.0
"""MKB c48 / c56 whole-step period program (W1 ws_dcp4) microbench / AOT cases: L DCP 4 decode layers (own caches and
weights per layer, scale pages one per 2 layers), each = DCP 4 attention + o_proj + Kernel A / EP MoE block (no
redundant experts) with qkvn. Served per-rank geometry and EP config as cases_dcp4.mkb_layer_dcp4 (same knobs:
MKB_L_KA, MKB_L_SCOPE, MKB_L_SLOTS, MKB_L_AR, MKB_L_RC; served c48 env + S0 flags).

  mkb_ws_dcp4   ws_dcp4.ws_dcp4_call: ONE call for all L layers (fori_loop over L / nl periods of nl layers)
  mkb_seq_dcp4  the per-layer MK today: dcp4_layer.layers_dcp4 calls of WSD_NLC layers each (L / NLC calls; L8 with
                NLC 4 = "L4x2"), qkv / residual chained between calls
Same Pool arrays: the ws case's [L, ...] stacks are built from the per-layer operands of the seq case, so both see the
same bits (checksums of qkv / residual comparable). Kernel A's phase layout in ws drops "o" (the parent holds the o_proj
partial and the residual in VMEM; same bits).
Env: WSD_L (layers, default 8), WSD_NL (ws period, default 2), WSD_NLC (seq layers per call, default 4), WSD_KA (ws
Kernel A phase layout, default a+y).

  python -m vllm_torchtpu.kernels.experimental.mkb.tools.mb --env c48 --tokens 96,128,192 \\
     --arms vllm_torchtpu.kernels.experimental.mkb.tools.cases_wsdcp4:mkb_ws_dcp4 ...
  python -m vllm_torchtpu.kernels.experimental.mkb.tools.aot_sweep --env c48 --tokens 96,128,192 \\
     --case vllm_torchtpu.kernels.experimental.mkb.tools.cases_wsdcp4:mkb_ws_dcp4 --jobs 1
"""

import dataclasses
import functools
import os

import jax.numpy as jnp
import numpy as np
from jax import lax

from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C
from vllm_torchtpu.kernels.experimental.mkb.tools import cases_dcp4 as K

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
WS_KA = "a+y"
SHARED = ("qkv", "cos_sin", "res", "seq_lens", "block_tables", "cu_q_lens", "distribution", "dcp_rank")
# per-layer families: name in mkb_layer_dcp4 -> family stem
FAMS = {"qkt_00": "qkt", "kv_00": "kv", "idx_00": "idx", "wo_00": "wo", "so_00": "so", "norm_w": "norm_w",
        "gate_w": "gate_w", "bias": "bias", "sh_w1": "sh_w1", "sh_s1": "sh_s1", "sh_w2": "sh_w2", "sh_s2": "sh_s2",
        "w13": "w13", "s13": "s13", "w2": "w2", "s2": "s2", "nw2": "nw2", "wq": "wq", "sq": "sq"}


def _knobs():
    return int(os.environ.get("WSD_L", "8")), int(os.environ.get("WSD_NL", "2")), int(os.environ.get("WSD_NLC", "4"))


def _base(t, cfg):
    """mkb_layer_dcp4's case (served geometry, EP knobs) and its one-layer operands by name."""
    case = K.mkb_layer_dcp4(t, cfg)
    return case, {o.name: o for o in case.operands}


def _per_layer(case, by, L):
    """[layer][family] -> Operand (own arrays per layer; scale pages per 2 layers: scale_<k>)."""
    from vllm_torchtpu.kernels.experimental.mkb.tools.cases_dcp4 import _layer_operands
    pages = case.meta["pages"]
    per = []
    for l in range(L):
        own = {o.name: o for o in _layer_operands(case.cfg, pages, l)}
        d = {}
        for nm, fam in FAMS.items():
            o = own.get(f"{fam}_{l:02d}") or dataclasses.replace(by[nm], name=f"{fam}_{l:02d}")
            d[fam] = o
        if l % 2 == 0:
            d["scale"] = own[K._scale(l)]
        per.append(d)
    return per


def _ep_cfg(case):
    m = case.meta
    return dict(ka=m["ka"], scope=m["scope"], slots=m["slots"], ar=m["ar"], rc=m["rc"])


def _plan(o, cfg, t, kv, idx):
    from vllm_torchtpu.kernels.experimental.mkb import prologue as pro
    sl, bt, cu, dist = K._meta(o)
    me = lax.axis_index("x").reshape(1).astype(I32)
    dr = lax.rem(me, K.DCP)
    pcfg = pro.PrologueCfg(kv_cache=kv, index_cache=idx, dcp=K.DCP, dcp4=True, index_heads=K.G,
                           decode_rows=cfg.decode_rows)
    m = pro.StepMeta(seq_lens=sl, block_tables=bt, query_start_loc=cu, request_distribution=dist,
                     positions=jnp.zeros((t,), I32), dcp_rank=dr, cos_sin_cache=o["cos_sin"])
    return pro.prologue(m, T=t, cfg=pcfg), (sl, bt, cu), me, dr


def mkb_seq_dcp4(t, cfg):
    L, _, nlc = _knobs()
    assert L % nlc == 0 and L % 2 == 0, (L, nlc)
    case, by = _base(t, cfg)
    cfg = case.cfg
    per = _per_layer(case, by, L)
    ops = [by[n] for n in SHARED] + [o for d in per for o in d.values()]
    k = _ep_cfg(case)
    n = cfg.n

    def fn(o):
        from vllm_torchtpu.kernels.experimental.mkb import c32b_mb_tab, dcp4_layer
        W = lambda fam, l: o[f"{fam}_{l:02d}"]  # noqa: E731
        plan, meta, me, dr = _plan(o, cfg, t, W("kv", 0), W("idx", 0))
        qkv, res = o["qkv"], o["res"]
        scs = {l // 2: o[K._scale(l)] for l in range(0, L, 2)}
        outs = {}
        tab = None if k["ar"] == "flat" else c32b_mb_tab.canonical_tab(k["ar"], n)
        for c0 in range(0, L, nlc):
            la = []
            for l in range(c0, c0 + nlc):
                tail = dcp4_layer.ep_tail(
                    t, res, W("norm_w", l), W("gate_w", l), W("bias", l), W("sh_w1", l), W("sh_s1", l), W("sh_w2", l),
                    W("sh_s2", l), W("w13", l)[None], W("s13", l)[None], W("w2", l)[None], W("s2", l)[None],
                    jnp.zeros((), I32), (W("nw2", l), W("wq", l), W("sq", l)), n=n, rank_axis="x",
                    num_experts=K.EP_E, local=K.EP_LOCAL, chunk=1536, slots=k["slots"], ar=k["ar"], ar_tab=tab,
                    interpret=cfg.interpret, overlap="a,b2,d", scope=k["scope"],
                    row_chunk=k["rc"] if k["rc"] < t else None, ka_scope=k["ka"], qkvn_late=True)
                la.append(dict(plan=plan, meta=meta, qkv=qkv, cos_sin=o["cos_sin"], qk_tab=W("qkt", l), kv=W("kv", l),
                               idx=W("idx", l), sc=scs[l // 2], o_w=W("wo", l), o_s=W("so", l), me=me, dcp_rank=dr,
                               row0=K._row0(l), tail=tail))
            if nlc % 2:  # layers of one call sharing a scale page see the in-call writes; odd NLC would split pages
                raise NotImplementedError("WSD_NLC even")
            qkv, res, *cs = dcp4_layer.layers_dcp4(la, geom=dcp4_layer.Dcp4Geom(t=t, h=K.H_MODEL),
                                                   interpret=cfg.interpret)
            for i, l in enumerate(range(c0, c0 + nlc)):
                outs[f"kv_{l:02d}"], outs[f"idx_{l:02d}"] = cs[3 * i], cs[3 * i + 1]
                scs[l // 2] = cs[3 * i + 2]
        outs.update({"qkv": qkv, "residual": res})
        outs.update({K._scale(2 * p): s for p, s in scs.items()})
        return dict(zip(outs, lax.optimization_barrier(tuple(outs.values()))))

    outputs = ("qkv", "residual", *[f"kv_{l:02d}" for l in range(L)], *[f"idx_{l:02d}" for l in range(L)],
               *[K._scale(l) for l in range(0, L, 2)])
    meta = dict(case.meta, variant="mkb_seq_dcp4", layers=L, nlc=nlc)
    # donated caches carry back into their operands (else the timed calls read deleted buffers)
    carry = {"qkv": "qkv", "residual": "res", **{k: k for k in outputs[2:]}}
    return C.Case("mkb_seq_dcp4", t, cfg, ops, fn, outputs, carry,
                  compare=("qkv", "residual"), family="dcp4_ws", meta=meta)


def mkb_ws_dcp4(t, cfg):
    L, nl, _ = _knobs()
    assert L % nl == 0 and nl % 2 == 0, (L, nl)
    case, by = _base(t, cfg)
    cfg = case.cfg
    per = _per_layer(case, by, L)
    ops = [by[n] for n in SHARED]
    for fam in FAMS.values():
        bs = tuple(d[fam] for d in per)
        b = bs[0]
        ops.append(C.Operand(f"{fam}_stk", (L, *b.shape), b.dtype, b.sharded, None, weight=b.weight, stacked=True,
                             stack=bs, donate=b.donate))
    scs = tuple(d["scale"] for d in per if "scale" in d)
    ops.append(C.Operand("scale_stk", (len(scs), *scs[0].shape), scs[0].dtype, scs[0].sharded, None, stacked=True,
                         stack=scs, donate=True))
    k = _ep_cfg(case)
    # Kernel A's phase layout in ws: "a" (AR1 landing buffers + routing table in the phase-A scope, freed before the
    # routed experts) + "y"; "o" is ep_moe only. Same bits for every set. WSD_KA overrides ("<T>=<knobs>;*=<knobs>").
    k["ka"] = K._per_t(os.environ.get("WSD_KA", ""), t, WS_KA)
    n = cfg.n

    def fn(o):
        from vllm_torchtpu.kernels.experimental.mkb import c32b_mb_tab, dcp4_layer, ws_dcp4
        S = lambda fam: o[f"{fam}_stk"]  # noqa: E731
        kv, idx, sc = S("kv"), S("idx"), o["scale_stk"]
        plan, meta, me, dr = _plan(o, cfg, t, kv[0], idx[0])
        h = K.H_MODEL
        gate = S("gate_w")
        r = lambda fam: S(fam).reshape(L, 1, -1).astype(F32)  # noqa: E731
        ep = ws_dcp4.ep_stage_dcp4(
            t, n=n, h=h, f=K.EP_F, e=gate.shape[1], is2=S("sh_w1").shape[2], num_experts=K.EP_E, local=K.EP_LOCAL,
            nq=K.NQ, gate_dtype=gate.dtype, sw_dtype=S("sh_w1").dtype, scale_pairs=S("s13").dtype == I32, chunk=1536,
            slots=k["slots"], ar=k["ar"], interpret=cfg.interpret, scope=k["scope"],
            row_chunk=k["rc"] if k["rc"] < t else None, ka_scope=k["ka"])
        ep_ops = dict(nw=r("norm_w"), bias=r("bias"), s1=r("sh_s1"), s2=r("sh_s2"), gate=gate, w1s=S("sh_w1"),
                      w2s=S("sh_w2"), w13=S("w13"), s13=S("s13"), w2=S("w2"), s2e=S("s2"),
                      moves=jnp.zeros((L, 2), I32))
        nxt_ops = dict(nw2=r("nw2"), wq=S("wq"), sq=r("sq"))
        tab = None if k["ar"] == "flat" else c32b_mb_tab.canonical_tab(k["ar"], n)
        period = ws_dcp4.Period(nl=nl, n=L // nl, rows0=tuple(K._row0(j) for j in range(nl)), sc_share=2)
        q2, r2, kv, idx, sc = ws_dcp4.ws_dcp4_call(
            plan, meta, o["qkv"], o["res"], o["cos_sin"], S("qkt"), kv, idx, sc, S("wo"), S("so"), me, dr, ep_ops,
            nxt_ops, period=period, geom=dcp4_layer.Dcp4Geom(t=t, h=h), ep=ep, ar_tab=tab, ovl="a,b2,d",
            interpret=cfg.interpret)
        out = {"qkv": q2, "residual": r2, "kv_stk": kv, "idx_stk": idx, "scale_stk": sc}
        return dict(zip(out, lax.optimization_barrier(tuple(out.values()))))

    meta = dict(case.meta, variant="mkb_ws_dcp4", layers=L, nl=nl)
    return C.Case("mkb_ws_dcp4", t, cfg, ops, fn, ("qkv", "residual", "kv_stk", "idx_stk", "scale_stk"),
                  {"qkv": "qkv", "residual": "res", "kv_stk": "kv_stk", "idx_stk": "idx_stk", "scale_stk": "scale_stk"},
                  compare=("qkv", "residual"), family="dcp4_ws", meta=meta)


def mkb_ws_dcp4_srv(t, cfg):
    """The served call form (W2/W3, mkb_wsd): per-layer KV / index caches, scale pages and o_proj weight / scale (lists:
    refswitch per DMA), the other weights as served-layout stacks (mkb_layout / norm stacks), the call's first layer as
    an operand (base), WSD_L layers per call (default 4), period WSD_NL. Per-T knobs: WSD_PRE (MKB_WSD_STAGE_PRE form, "<T>=<knobs>;*=<knobs>"), WSD_OWS (o_w in the
    attention scope, 0 / 1), WSD_RE (redundant slots per rank: 2 = served c48 rx2, cases.ep_moves' moves table,
    refine 1; needs one routed row chunk), WSD_AUX (aux rows, "+"-joined layer offsets; default "0"), WSD_KA, WSD_MB (stream
    max row bucket, WsdForm mb), WSD_OVL (routed schedule knobs, WsdForm ovl; default a+b2+d), plus
    cases_dcp4's MKB_L_SLOTS / MKB_L_RC / MKB_L_SCOPE / MKB_L_AR."""
    L, nl, _ = _knobs()
    assert L % nl == 0 and nl % 2 == 0, (L, nl)
    case, by = _base(t, cfg)
    cfg = case.cfg
    per = _per_layer(case, by, L)
    pre = K._per_t(os.environ.get("WSD_PRE", ""), t, "")
    ows = int(K._per_t(os.environ.get("WSD_OWS", ""), t, "0"))
    re_ = int(K._per_t(os.environ.get("WSD_RE", ""), t, "0"))
    aux = tuple(int(x) for x in os.environ.get("WSD_AUX", "0").split("+") if x)
    mb = int(K._per_t(os.environ.get("WSD_MB", ""), t, "0"))  # the stream's max row bucket (WsdForm mb)
    ovl = K._per_t(os.environ.get("WSD_OVL", ""), t, "a,b2,d").replace("+", ",")  # routed schedule (WsdForm ovl)
    g_ = K.EP_LOCAL + re_
    ops = [by[n] for n in SHARED]
    own = ("kv", "idx", "wo", "so")
    for l in range(L):
        ops += [per[l][f] for f in own]
    scs = tuple(d["scale"] for d in per if "scale" in d)
    ops += list(scs)
    for fam in FAMS.values():
        if fam in own:
            continue
        bs = tuple(d[fam] for d in per)
        b = bs[0]
        if re_ and fam in ("w13", "s13", "w2", "s2"):
            ops.append(C.Operand(f"{fam}_stk", (L, g_, *b.shape[1:]), b.dtype, b.sharded, b.init, weight=True,
                                 stacked=True))
        else:
            ops.append(C.Operand(f"{fam}_stk", (L, *b.shape), b.dtype, b.sharded, None, weight=b.weight,
                                 stacked=True, stack=bs, donate=b.donate))
    if re_:
        mv = C.ep_moves(cfg.n)
        ops.append(C.Operand("moves_stk", (L, mv.shape[0]), I32, False, np.broadcast_to(mv, (L, mv.shape[0])).copy()))
    k = _ep_cfg(case)
    k["ka"] = K._per_t(os.environ.get("WSD_KA", ""), t, WS_KA)
    n = cfg.n

    def fn(o):
        from vllm_torchtpu.kernels.experimental.mkb import c32b_mb_tab, dcp4_layer, ws_dcp4
        S = lambda fam: o[f"{fam}_stk"]  # noqa: E731
        kv = [o[per[l]["kv"].name] for l in range(L)]
        idx = [o[per[l]["idx"].name] for l in range(L)]
        sc = [o[s.name] for s in scs]
        wo = [o[per[l]["wo"].name] for l in range(L)]
        so = [o[per[l]["so"].name] for l in range(L)]
        plan, meta, me, dr = _plan(o, cfg, t, kv[0], idx[0])
        h = K.H_MODEL
        gate = S("gate_w")
        r = lambda fam: S(fam).reshape(L, 1, -1).astype(F32)  # noqa: E731
        ep = ws_dcp4.ep_stage_dcp4(
            t, n=n, h=h, f=K.EP_F, e=gate.shape[1], is2=S("sh_w1").shape[2], num_experts=K.EP_E, local=K.EP_LOCAL,
            nq=K.NQ, gate_dtype=gate.dtype, sw_dtype=S("sh_w1").dtype, scale_pairs=S("s13").dtype == I32, chunk=1536,
            slots=k["slots"], ar=k["ar"], interpret=cfg.interpret, scope=k["scope"],
            row_chunk=k["rc"] if k["rc"] < t else None, ka_scope=k["ka"], max_bucket=mb or None,
            **(dict(groups=g_, num_moves=o["moves_stk"].shape[1] // 2, refine=1) if re_ else {}))
        ep_ops = dict(nw=r("norm_w"), bias=r("bias"), s1=r("sh_s1"), s2=r("sh_s2"), gate=gate, w1s=S("sh_w1"),
                      w2s=S("sh_w2"), w13=S("w13"), s13=S("s13"), w2=S("w2"), s2e=S("s2"),
                      moves=o["moves_stk"] if re_ else jnp.zeros((L, 2), I32))
        nxt_ops = dict(nw2=r("nw2"), wq=S("wq"), sq=r("sq"))
        tab = None if k["ar"] == "flat" else c32b_mb_tab.canonical_tab(k["ar"], n)
        period = ws_dcp4.Period(nl=nl, n=L // nl, rows0=tuple(K._row0(j) for j in range(nl)), sc_share=2)
        q2, r2 = o["qkv"], o["res"]
        for _call in range(int(os.environ.get("WSD_CALLS", "1"))):  # WSD_CALLS: the served step's repeated calls
            q2, r2, kv, idx, sc, *ax = ws_dcp4.ws_dcp4_call(
                plan, meta, q2, r2, o["cos_sin"], S("qkt"), kv, idx, sc, wo, so, me, dr, ep_ops,
                nxt_ops, period=period, geom=dcp4_layer.Dcp4Geom(t=t, h=h), ep=ep, ar_tab=tab, ovl=ovl,
                interpret=cfg.interpret, aux_rows=aux, valid=jnp.int32(t), stage_pre=pre, ow_scoped=ows,
                base=jnp.zeros((1,), I32))
        out = {"qkv": q2, "residual": r2, **({"aux": ax[0]} if ax else {})}
        return dict(zip(out, lax.optimization_barrier(tuple(out.values()))))

    meta = dict(case.meta, variant="mkb_ws_dcp4_srv", layers=L, nl=nl, pre=pre, ows=ows, re=re_)
    return C.Case("mkb_ws_dcp4_srv", t, cfg, ops, fn, ("qkv", "residual") + (("aux",) if aux else ()),
                  {"qkv": "qkv", "residual": "res"}, compare=("qkv", "residual"), family="dcp4_ws", meta=meta)
