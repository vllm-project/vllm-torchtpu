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
Env: WS_NL (layers, default 4), WS_FIRST (served id of layer 0, default 4; must be % 4 == 0), WS_AR ("form" = the
served Kernel A AR form per T via c32b_mb.ka_form, default; "flat"), WS_SERVED_PLACEMENT (default "1": served rx2
moves + trace routing bias per served layer, c32b_mb.ep32_operands; "0" = the old synthetic moves / bias).
"""

import dataclasses
import functools
import os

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


def ws_seq_fn(o, cfg, nl, moe="ep"):
    from vllm_torchtpu.kernels.experimental.mkb import c32_layer, ep_layer, ws_tp_tail
    sn = C._scale_name(cfg, 0)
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


def ws_period_fn(o, cfg, nl, moe="ep", bskip=None, pre=None):
    from vllm_torchtpu.kernels.experimental.mkb import ep_layer, ws_period, ws_tp_tail
    sn = C._scale_name(cfg, 0)
    kv, idx, sc = o["kv_stk"], o["idx_stk"], o[f"{sn}_stk"]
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
                        pre, ka=ka, ka_ops=ka_ops, offs=offs)


def _ep_stage(o, cfg, t, h, nq, gate, form):
    from vllm_torchtpu.kernels.experimental.mkb import ep_layer, ws_period
    return ep_layer.ep_stage(n=cfg.n, t=t, h=h, f=o["ep_w2_stk"].shape[2], e=gate.shape[1],
                           is2=o["sh_w1_stk"].shape[2], num_experts=B.E32, local=B.LOCAL32, groups=B.G32,
                           num_moves=o["ep_rx_moves_stk"].shape[1] // 2, rank_axis="x", gate_dtype=gate.dtype,
                           sw_dtype=o["sh_w1_stk"].dtype, nq=nq, scale_pairs=o["ep_s13_stk"].dtype == I32,
                           refine=1, skip_padded=True, slots=SLOTS.get(t, 3), chunk=min(1536, B.F_EP), hier=form,
                           interpret=cfg.interpret, qkvn_late=True, max_bucket=ws_period.STREAM_MAX_BUCKET)


def _period_call(o, cfg, nl, sn, kv, idx, sc, plan, meta, me, s_table, geom, ep, ep_ops, tab, r, h, nq, bskip=None,
                 pre=None, ka=None, ka_ops=None, offs=()):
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
            hook=HOOK(k, o) if HOOK is not None else None, **kseg(ka, ka_ops, period))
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


def ws_seq(t, cfg, nl=None, moe="ep"):
    cfg, nl = _cfg(cfg), nl or NL
    ops, pages = _operands(t, cfg, nl, stacked=False, moe=moe)
    sn = C._scale_name(cfg, 0)
    outs = ("qkv", "residual", sn, *[f"kv_{l:02d}" for l in range(nl)], *[f"idx_{l:02d}" for l in range(nl)])
    carry = {k: k for k in outs}
    return C.Case("ws_seq" + {"tp": "_tp", "mix": "_ka", "kall": "_kall"}.get(moe, ""), t, cfg, ops,
                  functools.partial(ws_seq_fn, cfg=cfg, nl=nl, moe=moe), outs, carry,
                  compare=("qkv", "residual"), family="ws", meta=dict(pages=pages, layers=nl))


def ws_period(t, cfg, nl=None, moe="ep", bskip=None, pre=None, name=None):
    cfg, nl = _cfg(cfg), nl or NL
    ops, pages = _operands(t, cfg, nl, stacked=True, moe=moe)
    sn = C._scale_name(cfg, 0)
    outs = ("qkv", "residual", "kv_stk", "idx_stk", f"{sn}_stk")
    carry = {k: k for k in outs}
    return C.Case(name or ("ws_period" + {"tp": "_tp", "mix": "_ka", "kall": "_kall"}.get(moe, "") + ("_pre" if pre else "")), t, cfg, ops,
                  functools.partial(ws_period_fn, cfg=cfg, nl=nl, moe=moe, bskip=bskip, pre=pre), outs, carry,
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
