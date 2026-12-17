# SPDX-License-Identifier: Apache-2.0
"""WS5 case factories: the c16 decode chain with the EP segment. One step = `layers` Kernel A layers (served ids
first_layer..) then `ep_layers` EP layers (the c16 dash split: KA 3-25 = 23 layers, EP 26-59 = 34 layers).

    mb --arms vllm_torchtpu.kernels.experimental.mkb.ep_chain:served_c16,vllm_torchtpu.kernels.experimental.mkb.ep_chain:mkb_c16 \\
       --pairs served_c16:mkb_c16 --set layers=23 --set ep_layers=34 [--set stack=o_w+o_s+w1+w2+s1+s2]

served_c16: per layer the served chain pieces (cases.served_attention -> o_proj split-e4m3 -> Kernel A with qkvn
for the KA layers / mkb.ep_layer.ep_moe with qkvn for the EP layers); the KA -> EP boundary runs the last KA layer
with qkvn for the first EP layer (the EP-flag form; the bitwise served front = XLA add+norm + split-e4m3 qkv is a
separate item). The last EP layer runs qkvn on a stand-in next layer (its nw2 / wq / sq) so every call has the same
outputs. mkb_c16: the same operands, KA tw / ts and the EP router / bias / moves copies and expert weights as
pool-built stacks (bitwise to the per-layer arrays); with cfg.stack the o_proj / shared groups as stacks over all
layers too (stack_offset = the segment's first row); per layer one jitted layers_call (nl = 1).
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from vllm_torchtpu.kernels.experimental.mkb import attn_stage, ep_layer, indexer_loop, layer as ly, prologue
from vllm_torchtpu.kernels.experimental.mkb.chain_adapter import SMEM_NAMES, _layer_jit
from vllm_torchtpu.kernels.experimental.mkb.layer_adapter import _s_table, write_plan
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused, msa_fp4, msa_write
from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as qnr

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
EP_STK = ("ep_gate", "ep_bias", "ep_w13", "ep_s13", "ep_w2", "ep_s2", "ep_rx_moves")


def _attn_ops(cfg, l, pages):
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    HQ, D = cases.HQ, cases.D
    return ([cases.Operand(f"qkt_{l:02d}", (HQ + 3, D), F32, False, cases.normal(0.1, 1.0)),
             cases.Operand(f"wo_{l:02d}", (HQ * D, cfg.h), cases.E4M3, True, cases.normal(64.0), weight=True),
             cases.Operand(f"so_{l:02d}", (cfg.h,), BF16, True, cases.const(2.0 ** -12)),
             cases.Operand(f"nw2_{l:02d}", (cfg.h,), F32, False, cases.normal(0.1, 1.0)),
             cases.Operand(f"wq_{l:02d}", (cfg.h, (HQ + 4) * D), cases.E4M3, True, cases.normal(64.0), weight=True),
             cases.Operand(f"sq_{l:02d}", ((HQ + 4) * D,), BF16, True, cases.const(2.0 ** -10))]
            + cases._cache_operands(cfg, pages, l))


def xla_front_fn(moe_out, res, nw, wq, sq, eps=1e-6):
    """The served front of the first EP layer (layer 26 at the c16 split): ir_ops fused_add_rms_norm of (MoE out,
    residual) with its input-norm weight, then the split-e4m3 qkv projection (quant.py -> fp8_split)."""
    from vllm_torchtpu.kernels.experimental.mkb import dense_stage
    from vllm_torchtpu.models.minimax_m3 import fp8_split
    xn, r = dense_stage.ref_add_norm(moe_out, res, nw.reshape(1, -1), eps)
    return fp8_split.split_e4m3_matmul(xn, wq, sq), r


def _stack_offsets(stack, seg0):
    """Row map of each stacked group for a segment starting at chain layer seg0 (l0 = the segment's own row): the
    o_proj / shared / qk stacks have one row per chain layer, the norm stack two (norm_hoist: 2 l + 1 = the
    post-attention norm, 2 l + 2 = the next layer's input norm)."""
    off = {}
    for n in stack:
        if n == "norm_w":
            off[n] = (2, 2 * seg0 + 1)
        elif n == "nw2":
            off[n] = (2, 2 * seg0 + 2)
        else:
            off[n] = seg0
    return off


@functools.lru_cache(maxsize=None)
def _seg_jit(cfg, rows, interpret, qkvn, stack, ep):
    """jit(len(rows) consecutive MKB layers in one layers_call, layer i at static scale row0 rows[i]): Kernel A
    layers (ep False; qkvn False = the last KA layer before the XLA front, nl = 1) or EP layers (ep True). The
    STACKABLE groups come from stacks (row map: _stack_offsets of the segment's first chain layer); per-layer
    operands: one dict per layer."""
    from vllm_torchtpu.kernels.experimental.mkb.layer_adapter import _ka_parts
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases

    nl = len(rows)
    hier = str(getattr(cfg, "moe_hier", "") or "") or None
    tab = None
    if hier:  # the served two-level (or RH) all-reduce's layout table of this mesh (TPU device coords)
        from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier_ar
        from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh_ar
        from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk
        mod = rh_ar if mk.rh_form(hier) is not None else hier_ar
        tab = np.asarray(mod.layout_table(jax.devices()[:cfg.n]), np.int32)

    def f(smem, shared, pers, stacked, meta):
        idx = pers[0]["idx"]
        t, nq = shared["qkv"].shape
        sl, bt, cu, dr = meta["sl"], meta["bt"], meta["cu"], meta["dr"]
        pps = bt.shape[0] // sl.shape[0]
        max_runs = smem["run_page"].shape[0]
        k0 = jnp.zeros((ly.write_rows(t), 1, cases.D), BF16)
        wps, fps = [], []
        for row0, per in zip(rows, pers):
            kv, sc = per["kv"], per["sc"]
            wps.append(msa_write.write_fp4_runs(kv, per["idx"], sc, row0, k0, k0, k0[:, 0], meta["pages"],
                                                meta["slots"], max_runs=max_runs, parts=True))
            fps.append(msa_dcp_fused.fused_attend_and_merge(
                dr, jnp.zeros((cases.HQ, t, cases.D), BF16), kv, jnp.zeros((t, 1, pps), F32), sl, bt, cu,
                msa_fp4.with_row0(sc, row0), meta["hadamard"], axis=attn_stage.dcp_partner("x"), dcp=cases.DCP,
                sm_scale=cases.D ** -0.5, topk=cases.TOPK, from_scores=cases.FROM, parts=True,
                interpret=interpret))
        moe, kp = None, None
        if ep:
            mv = stacked["ep_rx_moves"]
            moe = ep_layer.ep_stage(n=cfg.n, t=t, h=cfg.h, f=cases.EP_F, e=cfg.e, is2=2 * cfg.is_,
                                    num_experts=cfg.e, local=cases.EP_LOCAL, groups=cases.EP_G,
                                    num_moves=mv.shape[-1] // 2, rank_axis="x", nq=nq, interpret=interpret,
                                    hier=hier)
        else:
            kp = _ka_parts(cfg, t, nq if qkvn else 0, interpret, hier=hier)
        table = shared["table"]
        isc, idx_opts = indexer_loop.stage_config(idx.shape, idx.dtype, table.shape, table.dtype,
                                                  meta["idx_pps"].shape[0])
        geom = ly.LayerGeom(t=t, h=cfg.h, nq_heads=cases.HQ, d=cases.D, rotary=shared["cos_sin"].shape[1], nq=nq,
                            q_pad=meta["q_pad"].shape[0], max_tiles=meta["max_tiles"].shape[0], pages_per_seq=pps,
                            max_runs=max_runs, e=cfg.e, is2=2 * cfg.is_, oproj_at=cfg.oproj_at, moe_hier=hier or "",
                            idx_opts=idx_opts)
        me = lax.axis_index("x").reshape(1).astype(I32) if interpret else None
        # stacks over all layers (o_proj / shared / norms): row = l0 (the segment's own row) + its first chain row
        call = ly.layers_call(geom, nl, write_parts=wps, fused_parts=fps, ka_parts=kp, idx_scratch=isc,
                              interpret=interpret, me=me, moe=moe, qkvn=qkvn, stack=stack,
                              stack_offset=_stack_offsets(stack, cfg.layers if ep else 0))
        per_n, stk_n = ly.operand_groups(moe, stack)
        extra = [jnp.asarray(tab)] if hier else []
        lead = () if me is None else (me,)  # the interpreter's rank operand (layers_call me=)
        return call(*lead, *[smem[n] for n in SMEM_NAMES], smem["l0"], *extra, *[shared[n] for n in ly.SHARED],
                    *[per[n] for per in pers for n in per_n], *[stacked[n] for n in stk_n])

    return jax.jit(f)


def groups(first, n, nl, alone=()):
    """Consecutive chain layers 0..n-1 (served ids first + l) in calls of at most nl layers, each call starting at
    a served id that is a multiple of 4 (one compiled variant per 4-layer scale-row cycle) except a leading
    remainder; chain layers in `alone` get a call of their own (c16, nl 4: KA 3 | 4-7 | ... | 24 | 25 (front),
    EP 26-27 | 28-31 | ... | 56-59)."""
    out, cur = [], []
    for l in range(n):
        lid = first + l
        if cur and (l in alone or len(cur) == nl or (nl > 1 and lid % 4 == 0)):
            out.append(cur)
            cur = []
        cur.append(l)
        if l in alone:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def ep_groups(first, n, nl, aux=()):
    """The served TPU_MINIMAX_M3_MK_BACKBONE_NL_EP grouping of EP chain layers 0..n-1 (served ids first + l): calls
    of up to nl layers with no id alignment, a new call at each served id in aux, the last layer alone."""
    out, cur = [], []
    for l in range(n - 1):
        if cur and (len(cur) == nl or first + l in aux):
            out.append(cur)
            cur = []
        cur.append(l)
    if cur:
        out.append(cur)
    return out + [[n - 1]]


def served_c16(t, cfg):
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    nka, nep = cfg.layers, cfg.ep_layers
    nl = nka + nep
    base = cases.served_layer(t, cfg, layers=nka)
    pages = base.meta["pages"]
    ops = list(base.operands)
    scales = {o.name for o in ops if o.name.startswith("scale_")}
    for l in range(nka, nl):
        ops += _attn_ops(cfg, l, pages) + cases.ep_operands(cfg, l)
        sn = cases._scale_name(cfg, l)
        if sn not in scales:
            scales.add(sn)
            ops.append(cases.Operand(sn, (pages, msa_fp4.SCALE_ROWS, cases.PAGE), F32, True,
                                     cases.uniform(0.02, 0.1), donate=True))

    xla_front = getattr(cfg, "front", "") == "xla"

    def fn(o):
        o = dict(o)
        meta = (o["seq_lens"], o["block_tables"], o["cu_q_lens"], o["distribution"])
        qkv, res = o["qkv"], o["residual"]
        for l in range(nl):
            sn = cases._scale_name(cfg, l)
            att, o[f"kv_{l:02d}"], o[f"idx_{l:02d}"], o[sn] = cases.served_attention(
                qkv, o["cos_sin"], o[f"qkt_{l:02d}"], o[f"kv_{l:02d}"], o[f"idx_{l:02d}"], o[sn],
                2 * ((cfg.first_layer + l) % 4), meta, o["hadamard"], cfg)
            xa = cases.o_proj(att, o[f"wo_{l:02d}"], o[f"so_{l:02d}"])
            nxt = (o[f"nw2_{l:02d}"], o[f"wq_{l:02d}"], o[f"sq_{l:02d}"])
            if l == nka - 1 and xla_front:  # served: last KA layer without qkvn, then the XLA front of layer nka
                out, res = cases.ka_served(xa, res, {nm: o[f"{nm}_{l:02d}"] for nm in cases.KA_NAMES}, None, cfg)
                qkv, res = xla_front_fn(out, res, *nxt)
            elif l < nka:
                qkv, res = cases.ka_served(xa, res, {nm: o[f"{nm}_{l:02d}"] for nm in cases.KA_NAMES}, nxt, cfg)
            else:
                qkv, res = cases.ep_served(xa, res, {nm: o[f"{nm}_{l:02d}"] for nm in cases.EP_NAMES}, nxt, cfg)
        out = {"qkv": qkv, "residual": res}
        out.update({k: o[k] for k in o if k.startswith(("kv_", "idx_", "scale_"))})
        return out

    donated = [x.name for x in ops if x.donate]
    return cases.Case("served_c16", t, cfg, ops, fn, tuple(donated), {k: k for k in donated},
                      compare=tuple(donated), family="ep_chain", meta=dict(base.meta, layers=nl))


def _per_layer(ops, cfg, l):
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    h = cfg.h
    w = lambda nm: ops[f"{nm}_{l:02d}"]  # noqa: E731
    return dict(qk_tab=w("qkt").astype(F32), kv=w("kv"), idx=w("idx"), sc=ops[cases._scale_name(cfg, l)],
                o_w=w("wo"), o_s=w("so").reshape(1, h).astype(F32), norm_w=w("norm_w").reshape(1, h).astype(F32),
                bias=w("bias").reshape(1, -1).astype(F32), s1=w("sh_s1").reshape(1, -1).astype(F32),
                s2=w("sh_s2").reshape(1, h).astype(F32), w1=w("sh_w1"), w2=w("sh_w2"),
                nw2=w("nw2").reshape(1, h).astype(F32), wq=w("wq"), sq=w("sq").reshape(1, -1).astype(F32),
                gate_w=w("gate_w"))


def mkb_c16_fn(ops, cfg):
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    nka, nep = cfg.layers, cfg.ep_layers
    stack = tuple(x for x in cfg.stack.split("+") if x)
    qkv, res = ops["qkv"], ops["residual"]
    t = qkv.shape[0]
    interpret = cfg.interpret
    dr = cases._dcp_rank()
    sl, bt, cu, dist = ops["seq_lens"], ops["block_tables"], ops["cu_q_lens"], ops["distribution"]
    kv0, idx0 = ops["kv_00"], ops["idx_00"]
    meta = prologue.StepMeta(seq_lens=sl, block_tables=bt, query_start_loc=cu, request_distribution=dist,
                             positions=jnp.zeros((t,), I32), dcp_rank=dr, cos_sin_cache=ops["cos_sin"])
    plan = prologue.prologue(meta, T=t, cfg=prologue.PrologueCfg(kv_cache=kv0, index_cache=idx0, dcp=cases.DCP,
                                                                  topk=cases.TOPK, decode_rows=cases.ROWS))
    wpl = write_plan(plan, kv0.shape[0], sl.shape[0])
    partner, factors = (jnp.asarray(m, BF16) for m in qnr._rope_matrices(cases.D, ops["cos_sin"].shape[1]))
    smem = dict(zip(("num_runs", "run_page", "run_lo", "run_hi", "run_tok0"), wpl["tables"]), work=plan.work,
                tile_info=plan.tile_info, seq_pages=plan.seq_pages, nwork=plan.nwork, col=plan.col, sp=plan.sp)
    shared = dict(cos_sin=ops["cos_sin"], partner=partner, factors=factors, table=plan.table, words=plan.words,
                  pos=plan.attn_pos, mask=plan.ka_valid.astype(F32).reshape(t, 1), s_table=_s_table(interpret))
    jmeta = dict(sl=sl, bt=bt, cu=cu, dr=dr, pages=wpl["pages"], slots=wpl["slots"], hadamard=ops["hadamard"],
                 q_pad=jnp.zeros((plan.q_pad,), I32), max_tiles=jnp.zeros((plan.max_tiles,), I32),
                 idx_pps=jnp.zeros((plan.pages_per_step,), I32))
    allstk = {n: ops["all_norms" if n in ("norm_w", "nw2") else f"all_{n}"] for n in stack}
    ka_stk = dict(tw=ops["tw"], ts=ops["ts"], **allstk)
    ep_stk = {n: ops[n] for n in EP_STK if n in ops}
    ep_stk.update(allstk)
    front = getattr(cfg, "front", "") == "xla"
    nl = max(1, int(getattr(cfg, "nl", 1)))
    segs = [(False, g) for g in groups(cfg.first_layer, nka, nl, alone=(nka - 1,) if front else ())]
    ep_nl = int(getattr(cfg, "ep_nl", 0))
    if ep_nl > 0:
        aux = {int(x) for x in str(getattr(cfg, "ep_aux", "")).split("+") if x}
        egs = ep_groups(cfg.first_layer + nka, nep, ep_nl, aux)
    else:
        egs = groups(cfg.first_layer + nka, nep, nl)
    segs += [(True, [nka + l for l in g]) for g in egs]
    for ep, g in segs:
        pers = []
        for l in g:
            per = _per_layer(ops, cfg, l)
            for n in stack:
                per.pop(n)
            pers.append(per)
        rows = tuple(2 * ((cfg.first_layer + l) % 4) for l in g)
        last_xla = not ep and front and g[-1] == nka - 1
        sm = dict(smem, l0=jnp.full((1,), g[0] - (nka if ep else 0), I32))
        a, res = _seg_jit(cfg, rows, bool(interpret), not last_xla, stack, ep)(
            sm, dict(shared, qkv=qkv, res=res), pers, ep_stk if ep else ka_stk, jmeta)
        if last_xla:
            l = g[-1]
            w = lambda nm: ops[f"{nm}_{l:02d}"]  # noqa: E731,B023
            qkv, res = xla_front_fn(a, res, w("nw2"), w("wq"), w("sq"))
        else:
            qkv = a
    caches = {k: ops[k] for k in ops if k.startswith(("kv_", "idx_", "scale_"))}
    qkv, res, caches = lax.optimization_barrier((qkv, res, caches))
    out = dict(caches)
    out.update(qkv=qkv, residual=res)
    return out


# the per-layer operand name feeding each stacked group
_SRC = dict(ep_gate="gate_w", ep_bias="bias", ep_w13="ep_w13", ep_s13="ep_s13", ep_w2="ep_w2", ep_s2="ep_s2",
            ep_rx_moves="ep_rx_moves", o_w="wo", o_s="so", w1="sh_w1", w2="sh_w2", s1="sh_s1", s2="sh_s2",
            qk_tab="qkt")


def mkb_c16(t, cfg):
    """served_c16's operands with KA tw / ts, the EP copies / experts (and cfg.stack groups over all layers) as
    pool-built [L, ...] stacks of the per-layer arrays (bitwise to them). Vector groups (o_s / s1 / s2) stack as
    [L, X] (the layout's form); the EP bias as [L, 1, E] (Kernel A's [1, E] row)."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    base = served_c16(t, cfg)
    nka, nep = cfg.layers, cfg.ep_layers
    by = {o.name: o for o in base.operands}
    ops = [o for o in base.operands if not o.name.startswith(("tw_", "ts_"))]

    def stack_of(name, src, layers):
        p = [by[f"{src}_{l:02d}"] for l in layers]
        return cases.Operand(name, (len(p), *p[0].shape), p[0].dtype, p[0].sharded, None, weight=p[0].weight,
                             stacked=True, stack=tuple(p))
    for nm in ("tw", "ts"):
        ops.append(stack_of(nm, nm, range(nka)))
    for nm in EP_STK if nep else ():  # ep_layers=0: the KA segment alone (no EP stacks)
        ops.append(stack_of(nm, _SRC[nm], range(nka, nka + nep)))
    names = [x for x in cfg.stack.split("+") if x]
    for nm in names:
        if nm in ("norm_w", "nw2"):
            continue
        ops.append(stack_of(f"all_{nm}", _SRC[nm], range(nka + nep)))
    if "norm_w" in names or "nw2" in names:  # the norm_hoist layout: row 2 l + 1 = norm_w(l), 2 l + 2 = nw2(l)
        rows = [by["nw2_00"]]
        for l in range(nka + nep):
            rows += [by[f"norm_w_{l:02d}"], by[f"nw2_{l:02d}"]]
        ops.append(cases.Operand("all_norms", (len(rows), *rows[0].shape), F32, False, None, stacked=True,
                                 stack=tuple(rows)))
    base.operands, base.name = ops, "mkb_c16"
    base.fn = functools.partial(_mkb_c16_cast, cfg=cfg)
    return base


def _mkb_c16_cast(ops, cfg):
    """The stacks' dtypes / row shapes as the MKB call takes them (casts of the stacks are XLA ops ahead of the
    layer calls: fine for the bench; the WS6 layout stores them so)."""
    ops = dict(ops)
    if "ep_bias" in ops:  # absent with ep_layers=0
        ops["ep_bias"] = ops["ep_bias"].astype(F32)[:, None, :]
    for nm in ("all_s1", "all_s2", "all_o_s", "all_qk_tab", "all_norms"):
        if nm in ops:
            ops[nm] = ops[nm].astype(F32)
    return mkb_c16_fn(ops, cfg)


def mkb_c16_hier(t, cfg):
    """mkb_c16 with the Kernel A / EP all-reduces on the two-level protocol (cfg.moe_hier, default "full") and the
    qkvn epilogue on its chunk landing order (TPU_MINIMAX_M3_MK_MOE_AR); moe_hier=rh / rh_<mode>[@parts]: RH."""
    import dataclasses

    case = mkb_c16(t, dataclasses.replace(cfg, moe_hier=str(getattr(cfg, "moe_hier", "") or "full")))
    case.name = "mkb_c16_hier"
    return case
