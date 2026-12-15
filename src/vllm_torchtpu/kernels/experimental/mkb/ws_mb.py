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
Env: WS_NL (layers, default 4), WS_FIRST (served id of layer 0, default 4; must be % 4 == 0), WS_AR ("form" = the
served Kernel A AR form per T via c32b_mb.ka_form, default; "flat").
"""

import dataclasses
import functools
import os

import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.experimental.mkb import c32_attn as M  # noqa: I001  (applies the c32 env first)
from vllm_torchtpu.kernels.experimental.mkb import c32b_mb as B
from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
NL = int(os.environ.get("WS_NL", "4"))
FIRST = int(os.environ.get("WS_FIRST", "4"))
AR = os.environ.get("WS_AR", "form")
# EP stream weight slots per T (a DMA pipeline depth: same bits). One program holds the attention persist + the Kernel A
# scope: T64 with the served 3 is 5.4 MiB over VMEM (AOT 12-15); WS_SLOTS="64:3" overrides.
SLOTS = {64: 2, 96: 2}
SLOTS.update({int(a): int(b) for a, b in (kv.split(":") for kv in os.environ.get("WS_SLOTS", "").split(",") if kv)})

# per-layer operand families (name prefix -> stacked name)
ATT = ("qkt", "wo", "so", "kv", "idx")
EPF = ("norm_w", "bias", "sh_s1", "sh_s2", "gate_w", "sh_w1", "sh_w2", "ep_w13", "ep_s13", "ep_w2", "ep_s2",
       "ep_rx_moves")
NXT = ("nxt_nw2", "nxt_wq", "nxt_sq")


def _ren(o, l):
    assert o.name.endswith("_00"), o.name
    return dataclasses.replace(o, name=f"{o.name[:-3]}_{l:02d}")


def _layer_ops(t, cfg, base_ops, l):
    """Layer l's per-layer operands (attention + EP block + its qkvn weights)."""
    nq = (M.HQ + 4) * M.D
    att = [_ren(o, l) for o in base_ops if o.name in ("qkt_00", "wo_00", "so_00", "kv_00", "idx_00")]
    ep = [_ren(o, l) for o in B.ep32_operands(cfg)]
    nxt = [C.Operand(f"nxt_nw2_{l:02d}", (cfg.h,), F32, False, C.normal(0.1, 1.0)),
           C.Operand(f"nxt_wq_{l:02d}", (cfg.h, nq), C.E4M3, True, C.normal(64.0), weight=True),
           C.Operand(f"nxt_sq_{l:02d}", (nq,), F32, True, C.const(2.0 ** -12))]
    return att + ep + nxt


def _operands(t, cfg, nl, stacked):
    base, pages = M._operands(t, cfg)
    per = [_layer_ops(t, cfg, base, l) for l in range(nl)]
    shared = [o for o in base if o.name not in ("qkt_00", "wo_00", "so_00", "kv_00", "idx_00")]
    if not stacked:
        return shared + [o for p in per for o in p], pages
    sn = C._scale_name(cfg, 0)
    ops = [o for o in shared if o.name != sn]
    (sco,) = [o for o in shared if o.name == sn]
    ops.append(C.Operand(f"{sn}_stk", (1, *sco.shape), sco.dtype, sco.sharded, None, stacked=True, stack=(sco,),
                         donate=True))
    for j, b in enumerate(per[0]):
        fam = b.name[:-3]
        ops.append(C.Operand(f"{fam}_stk", (nl, *b.shape), b.dtype, b.sharded, None, weight=b.weight,
                             stacked=True, stack=tuple(p[j] for p in per), donate=b.donate))
    return ops, pages


def _form(t, cfg):
    return B.ka_form(t, cfg) if AR == "form" and not cfg.interpret else ("flat", None)


def _ep_kw(t):
    return dict(num_experts=B.E32, local=B.LOCAL32, groups=B.G32, refine=1, skip_padded=True,
                slots=SLOTS.get(t, 3), chunk=min(1536, B.F_EP))


def ws_seq_fn(o, cfg, nl):
    from vllm_torchtpu.kernels.experimental.mkb import c32_layer, ep_layer
    sn = C._scale_name(cfg, 0)
    plan, meta, me, s_table, geom, _ = B._plan({**o, "kv_00": o["kv_00"], "idx_00": o["idx_00"]}, cfg)
    t = o["qkv"].shape[0]
    ar, tab = _form(t, cfg)
    alias = cfg.interpret
    qkv, res, sc = o["qkv"], o["residual"], o[sn]
    kvs, idxs = [], []
    for l in range(nl):
        w = lambda nm: o[f"{nm}_{l:02d}"]  # noqa: E731
        xa, kv, idx, sc = c32_layer.c32_split_layer(
            plan, meta, qkv, o["cos_sin"], w("qkt"), w("kv"), w("idx"), sc, w("wo"),
            w("so").reshape(1, -1).astype(F32), s_table, me, row0=M._row0(cfg, l), geom=geom,
            interpret=cfg.interpret, alias_caches=alias)
        qkv, res = ep_layer.ep_moe(
            xa, res, w("norm_w"), w("gate_w"), w("bias"), w("sh_w1"), w("sh_s1"), w("sh_w2"), w("sh_s2"),
            w("ep_w13")[None], w("ep_s13")[None], w("ep_w2")[None], w("ep_s2")[None], w("ep_rx_moves"),
            jnp.zeros((), I32), n=cfg.n, rank_axis="x", qkv_next=(w("nxt_nw2"), w("nxt_wq"), w("nxt_sq")),
            ar=ar, ar_tab=tab, interpret=cfg.interpret, **_ep_kw(t))
        kvs.append(kv)
        idxs.append(idx)
    out = {"qkv": qkv, "residual": res, sn: sc}
    out.update({f"kv_{l:02d}": kvs[l] for l in range(nl)})
    out.update({f"idx_{l:02d}": idxs[l] for l in range(nl)})
    if not alias:
        out = dict(zip(out, lax.optimization_barrier(tuple(out.values()))))
    return out


def ws_period_fn(o, cfg, nl):
    from vllm_torchtpu.kernels.experimental.mkb import ep_layer, ws_period
    sn = C._scale_name(cfg, 0)
    kv, idx, sc = o["kv_stk"], o["idx_stk"], o[f"{sn}_stk"]
    plan, meta, me, s_table, geom, _ = B._plan({**o, "kv_00": kv[0], "idx_00": idx[0], sn: sc[0]}, cfg)
    t, h = o["residual"].shape
    nq = o["qkv"].shape[1]
    ar, tab = _form(t, cfg)
    form = None if ar in (None, "flat") else (ar[5:] if ar.startswith("hier_") else ar)
    gate = o["gate_w_stk"]
    ep = ep_layer.ep_stage(n=cfg.n, t=t, h=h, f=o["ep_w2_stk"].shape[2], e=gate.shape[1],
                           is2=o["sh_w1_stk"].shape[2], num_experts=B.E32, local=B.LOCAL32, groups=B.G32,
                           num_moves=o["ep_rx_moves_stk"].shape[1] // 2, rank_axis="x", gate_dtype=gate.dtype,
                           sw_dtype=o["sh_w1_stk"].dtype, nq=nq, scale_pairs=o["ep_s13_stk"].dtype == I32,
                           refine=1, skip_padded=True, slots=SLOTS.get(t, 3), chunk=min(1536, B.F_EP), hier=form,
                           interpret=cfg.interpret)
    r = lambda nm, n: o[f"{nm}_stk"].reshape(nl, 1, n).astype(F32)  # noqa: E731
    ep_ops = dict(nw=r("norm_w", h), bias=r("bias", gate.shape[1]), s1=r("sh_s1", o["sh_s1_stk"].shape[1]),
                  s2=r("sh_s2", h), gate=gate, w1s=o["sh_w1_stk"], w2s=o["sh_w2_stk"], w13=o["ep_w13_stk"],
                  s13=o["ep_s13_stk"], w2=o["ep_w2_stk"], s2e=o["ep_s2_stk"], moves=o["ep_rx_moves_stk"])
    nxt_ops = dict(nw2=r("nxt_nw2", h), wq=o["nxt_wq_stk"], sq=r("nxt_sq", nq))
    period = ws_period.Period(nl=4, n=nl // 4, rows0=tuple(M._row0(cfg, j) for j in range(4)))
    qkv, res, kv, idx, sc = ws_period.ws_period_call(
        plan, meta, o["qkv"], o["residual"], o["cos_sin"], o["qkt_stk"], kv, idx, sc, o["wo_stk"],
        r("so", h), s_table, me, ep_ops, nxt_ops, period=period, geom=geom, ep=ep, ar_tab=tab,
        interpret=cfg.interpret, alias_caches=cfg.interpret)
    out = {"qkv": qkv, "residual": res, "kv_stk": kv, "idx_stk": idx, f"{sn}_stk": sc}
    if not cfg.interpret:
        out = dict(zip(out, lax.optimization_barrier(tuple(out.values()))))
    return out


def _cfg(cfg):
    assert FIRST % 4 == 0 and NL % 4 == 0, (FIRST, NL)
    return dataclasses.replace(cfg, first_layer=FIRST)


def ws_seq(t, cfg, nl=None):
    cfg, nl = _cfg(cfg), nl or NL
    ops, pages = _operands(t, cfg, nl, stacked=False)
    sn = C._scale_name(cfg, 0)
    outs = ("qkv", "residual", sn, *[f"kv_{l:02d}" for l in range(nl)], *[f"idx_{l:02d}" for l in range(nl)])
    carry = {k: k for k in outs}
    return C.Case("ws_seq", t, cfg, ops, functools.partial(ws_seq_fn, cfg=cfg, nl=nl), outs, carry,
                  compare=("qkv", "residual"), family="ws", meta=dict(pages=pages, layers=nl))


def ws_period(t, cfg, nl=None):
    cfg, nl = _cfg(cfg), nl or NL
    ops, pages = _operands(t, cfg, nl, stacked=True)
    sn = C._scale_name(cfg, 0)
    outs = ("qkv", "residual", "kv_stk", "idx_stk", f"{sn}_stk")
    carry = {k: k for k in outs}
    return C.Case("ws_period", t, cfg, ops, functools.partial(ws_period_fn, cfg=cfg, nl=nl), outs, carry,
                  compare=("qkv", "residual"), family="ws", meta=dict(pages=pages, layers=nl))
