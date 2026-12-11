# SPDX-License-Identifier: Apache-2.0
"""WS4 case factories for the MKB L-layer Kernel A chain vs the served chain (cases.served_layer, default L = 28 =
served layers 3..30).

    mb --arms vllm_torchtpu.kernels.experimental.mkb.chain_adapter:served_chain,\\
              vllm_torchtpu.kernels.experimental.mkb.chain_adapter:mkb_chain \\
       --pairs served_chain:mkb_chain --set layers=28

served_chain: cases.served_layer unchanged, but every post-call cache is compared (not only qkv / residual).
mkb_chain: the same operands except the per-layer gate_w / tw / ts, which are replaced by [L, ...] stacks the pool
builds from the same per-layer arrays (so a bitwise pair is meaningful). Per rank:
  - the WS2 step prologue runs ONCE (StepPlan from seq_lens / block_tables / cu_q_lens / distribution) and feeds
    every layer;
  - layer l (served id first_layer + l) = one mkb.layer.layers_call(nl = 1) with l0 = l into the stacks. The call
    is wrapped in jax.jit, one jitted function per static scale row0 = 2 * (id % 4) (4 variants = 4 distinct
    compiled kernels), so lowering is cached and every layer of a variant reuses it;
  - layer first_layer's qkv is the case's qkv operand, as served_layer feeds it to its first served_attention; the
    later layers take the previous call's Kernel A qkvn output (the carry), as served layers 4..30 do;
  - caches are written in place (write-through) and returned after an optimization barrier with the last call's
    outputs (layer_adapter.mkb_layer's contract).
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.experimental.mkb import attn_stage, indexer_loop, layer as ly, prologue
from vllm_torchtpu.kernels.experimental.mkb.layer_adapter import _ka_parts, _probe, _s_table
from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4, msa_write
from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as qnr

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
SMEM_NAMES = ("num_runs", "run_page", "run_lo", "run_hi", "run_tok0", "work", "tile_info", "seq_pages", "nwork",
              "col", "sp")


def served_chain(t, cfg):
    """cases.served_layer (L = cfg.layers) comparing qkv, residual and every post-call cache."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    c = cases.served_layer(t, cfg)
    c.name = "served_chain"
    c.compare = tuple(c.outputs)
    return c


@functools.lru_cache(maxsize=None)
def _layer_jit(cfg, rows, interpret, stack=(), wdma_at=None, prestage="", cands=False):
    """jit(len(rows) MKB layers in one layers_call, layer i at static scale row0 rows[i]): (smem, shared, pers,
    stacked, meta) pytrees -> (qkv, residual); pers = one per-layer dict per layer. An int rows = (rows,).
    cands: the fused attention in the served candidates form (LayerGeom.cands) instead of "cs"."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    rows = (rows,) if isinstance(rows, int) else tuple(rows)
    nl = len(rows)

    def f(smem, shared, pers, stacked, meta):
        if isinstance(pers, dict):
            pers = [pers]
        idx = pers[0]["idx"]
        t, nq = shared["qkv"].shape
        sl, bt, cu, dr = meta["sl"], meta["bt"], meta["cu"], meta["dr"]
        pps = bt.shape[0] // sl.shape[0]
        max_runs = smem["run_page"].shape[0]
        k0 = jnp.zeros((ly.write_rows(t), 1, cases.D), BF16)
        wps, fps, cc = [], [], ()
        for row0, per in zip(rows, pers):
            kv, sc = per["kv"], per["sc"]
            wps.append(msa_write.write_fp4_runs(kv, per["idx"], sc, row0, k0, k0, k0[:, 0], meta["pages"],
                                                meta["slots"], max_runs=max_runs, parts=True))
            fp, cc = ly.fused_parts_for(dr, kv, msa_fp4.with_row0(sc, row0), sl, bt, cu, meta["hadamard"], t=t,
                                        hq=cases.HQ, d=cases.D, axis=attn_stage.dcp_partner("x"),
                                        sm_scale=cases.D ** -0.5, topk=cases.TOPK, from_scores=cases.FROM,
                                        cands=cands, interpret=interpret)
            fps.append(fp)
        kp = _ka_parts(cfg, t, nq, interpret, wdma_at)
        table = shared["table"]
        isc, idx_opts = indexer_loop.stage_config(idx.shape, idx.dtype, table.shape, table.dtype,
                                                  meta["idx_pps"].shape[0])
        geom = ly.LayerGeom(t=t, h=cfg.h, nq_heads=cases.HQ, d=cases.D, rotary=shared["cos_sin"].shape[1], nq=nq,
                            q_pad=meta["q_pad"].shape[0], max_tiles=meta["max_tiles"].shape[0], pages_per_seq=pps,
                            max_runs=max_runs, e=cfg.e, is2=2 * cfg.is_,
                            oproj_at=getattr(cfg, "oproj_at", "entry"), ka_prestage=prestage,
                            idx_opts=idx_opts, cands=cc)
        me = lax.axis_index("x").reshape(1).astype(I32) if interpret else None
        call = ly.layers_call(geom, nl, write_parts=wps, fused_parts=fps, ka_parts=kp, idx_scratch=isc,
                              interpret=interpret, me=me, stack=stack, stack_offset={n: 0 for n in stack},
                              probe=_probe(cfg))
        per_n, stk_n = ly.operand_groups(None, stack)
        lead = () if me is None else (me,)  # the interpreter's rank operand (layers_call me=)
        q2, r2 = call(*lead, *[smem[n] for n in SMEM_NAMES], smem["l0"], *[shared[n] for n in ly.SHARED],
                      *[per[n] for per in pers for n in per_n], *[stacked[n] for n in stk_n])
        return q2, r2

    return jax.jit(f)


def mkb_chain_fn(ops, cfg, stack=(), nl=1, wdma_at=None, prestage="", cands=False):
    """Per rank: the served_layer (L = cfg.layers) operands with stacked gate_w / tw / ts -> its outputs.
    nl: layers per layers_call (consecutive layers grouped; the last call takes the remainder). wdma_at: Kernel A's
    weight-DMA start (None = KA_SERVED's); prestage: LayerGeom.ka_prestage; cands: the fused attention in the served
    candidates form (LayerGeom.cands)."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    qkv, res = ops["qkv"], ops["residual"]
    t, nq = qkv.shape
    h = cfg.h
    interpret = cfg.interpret
    dr = cases._dcp_rank()
    sl, bt, cu, dist = ops["seq_lens"], ops["block_tables"], ops["cu_q_lens"], ops["distribution"]
    kv0, idx0 = ops["kv_00"], ops["idx_00"]

    # WS2 step prologue, once per step (positions / rotary cache unused: the case feeds cos_sin itself).
    meta = prologue.StepMeta(seq_lens=sl, block_tables=bt, query_start_loc=cu, request_distribution=dist,
                             positions=jnp.zeros((t,), I32), dcp_rank=dr, cos_sin_cache=ops["cos_sin"])
    plan = prologue.prologue(meta, T=t, cfg=prologue.PrologueCfg(kv_cache=kv0, index_cache=idx0, dcp=cases.DCP,
                                                                  topk=cases.TOPK, decode_rows=cases.ROWS))
    from vllm_torchtpu.kernels.experimental.mkb.layer_adapter import write_plan
    wpl = write_plan(plan, kv0.shape[0], sl.shape[0])
    if plan.attn_table.shape != plan.table.shape:
        raise NotImplementedError("mkb_chain: one table for the indexer and the fused call")

    partner, factors = (jnp.asarray(m, BF16) for m in qnr._rope_matrices(cases.D, ops["cos_sin"].shape[1]))
    smem = dict(zip(("num_runs", "run_page", "run_lo", "run_hi", "run_tok0"), wpl["tables"]), work=plan.work, tile_info=plan.tile_info, seq_pages=plan.seq_pages,
                nwork=plan.nwork, col=plan.col, sp=plan.sp)
    shared = dict(cos_sin=ops["cos_sin"], partner=partner, factors=factors, table=plan.table, words=plan.words,
                  pos=plan.attn_pos, mask=plan.ka_valid.astype(F32).reshape(t, 1),
                  s_table=ops["s_table"] if "s_table" in ops else _s_table(interpret))
    # Static geometry rides as the shapes of dummy arrays (jit-cache friendly; DCE'd).
    jmeta = dict(sl=sl, bt=bt, cu=cu, dr=dr, pages=wpl["pages"], slots=wpl["slots"], hadamard=ops["hadamard"],
                 q_pad=jnp.zeros((plan.q_pad,), I32), max_tiles=jnp.zeros((plan.max_tiles,), I32),
                 idx_pps=jnp.zeros((plan.pages_per_step,), I32))
    stacked = dict(tw=ops["tw"], ts=ops["ts"])
    stacked.update({nm: ops[nm] for nm in stack})
    out = {}
    pers, rows = [], []
    for l in range(cfg.layers):
        lid = cfg.first_layer + l
        sn = cases._scale_name(cfg, l)
        w = lambda nm: ops[f"{nm}_{l:02d}"]  # noqa: E731,B023
        if f"o_s_{l:02d}" in ops or "o_s" in ops:  # load-time operands from the pool (precast)
            per = {nm: ops[f"{nm}_{l:02d}"] for nm in PRECAST if f"{nm}_{l:02d}" in ops}
            per.update(qk_tab=w("qkt"), kv=w("kv"), idx=w("idx"), sc=ops[sn], wq=w("wq"), gate_w=w("gate_w"))
            per.update({nm: w(src) for nm, src in (("o_w", "wo"), ("w1", "sh_w1"), ("w2", "sh_w2"))
                        if nm not in stack})
        else:
            per = dict(qk_tab=w("qkt").astype(F32), kv=w("kv"), idx=w("idx"), sc=ops[sn], o_w=w("wo"),
                       o_s=w("so").reshape(1, h).astype(F32), norm_w=w("norm_w").reshape(1, h).astype(F32),
                       bias=w("bias").reshape(1, -1).astype(F32), s1=w("sh_s1").reshape(1, -1).astype(F32),
                       s2=w("sh_s2").reshape(1, h).astype(F32), w1=w("sh_w1"), w2=w("sh_w2"),
                       nw2=w("nw2").reshape(1, h).astype(F32), wq=w("wq"), sq=w("sq").reshape(1, -1).astype(F32),
                       gate_w=w("gate_w"))
        pers.append(per)
        rows.append(2 * (lid % 4))
        if len(pers) < nl and l + 1 < cfg.layers:
            continue
        sm = dict(smem, l0=jnp.full((1,), l + 1 - len(pers), I32))
        fn = _layer_jit(cfg, tuple(rows), bool(interpret), stack, wdma_at, prestage, bool(cands))
        qkv, res = fn(sm, dict(shared, qkv=qkv, res=res), pers, stacked, jmeta)
        pers, rows = [], []
    caches = {k: ops[k] for k in ops if k.startswith(("kv_", "idx_", "scale_"))}
    qkv, res, caches = lax.optimization_barrier((qkv, res, caches))
    out.update(caches)
    out.update(qkv=qkv, residual=res)
    return out


def mkb_chain(t, cfg):
    """Case: served_layer's operands with gate_w / tw / ts as pool-built [L, ...] stacks; mkb_chain_fn."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    base = served_chain(t, cfg)
    nl = cfg.layers
    stk = ("tw", "ts")  # gate_w stays per-layer (the served XLA router reads it too)
    per = {nm: [o for o in base.operands if o.name in {f"{nm}_{l:02d}" for l in range(nl)}] for nm in stk}
    ops = [o for o in base.operands if not any(o.name[:-3] == nm and o.name[-3] == "_" for nm in stk)]
    for nm in stk:
        p = sorted(per[nm], key=lambda o: o.name)
        b0 = p[0]
        ops.append(cases.Operand(nm, (nl, *b0.shape), b0.dtype, b0.sharded, None, weight=b0.weight, stacked=True,
                                 stack=tuple(p)))
    base.operands = ops
    base.name = "mkb_chain"
    base.fn = functools.partial(mkb_chain_fn, cfg=cfg)
    return base


# ---- load-time operands (the real model casts / reshapes these once at load, builds s_table once) ----

# per-layer layer operand name -> (served source name, per-rank shape fn, f32 cast)
PRECAST = ("o_s", "norm_w", "bias", "s1", "s2", "nw2", "sq")
_PRECAST_SRC = dict(o_s="so", norm_w="norm_w", bias="bias", s1="sh_s1", s2="sh_s2", nw2="nw2", sq="sq")
_STACK_SRC = dict(o_w="wo", w1="sh_w1", w2="sh_w2", o_s="so", s1="sh_s1", s2="sh_s2")


def _row_f32(x):
    return x.reshape(1, -1).astype(F32)


def precast_operands(base, cfg, stack=()):
    """base.operands with the per-layer small XLA-side casts replaced by pool-built [1, X] f32 operands (and the
    `stack` subset of layer.STACKABLE as [L, ...] stacks of the same per-layer arrays), plus s_table built once on
    the device (numpy init: never computed inside a jit). The originals they replace are dropped."""
    import numpy as np
    from vllm_torchtpu.kernels.experimental.mkb import oproj_stage
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    nl = cfg.layers
    by = {o.name: o for o in base.operands}
    drop, add = set(), []
    for nm in PRECAST:
        for l in range(nl):
            src = by[f"{_PRECAST_SRC[nm]}_{l:02d}"]
            drop.add(src.name)
            if nm in stack:
                continue
            add.append(cases.Operand(f"{nm}_{l:02d}", (1, src.shape[0]), F32, src.sharded,
                                     derive=(_row_f32, (src,))))
    for nm in stack:
        srcs = tuple(by[f"{_STACK_SRC[nm]}_{l:02d}"] for l in range(nl))
        drop.update(x.name for x in srcs)
        s0 = srcs[0]
        if nm in ("o_s", "s1", "s2"):  # [L, X] f32 vector stacks
            fn = lambda *xs: jnp.stack([x.astype(F32) for x in xs])  # noqa: E731
            add.append(cases.Operand(nm, (nl, s0.shape[0]), F32, s0.sharded, derive=(fn, srcs), stacked=True))
        else:  # weight stacks [L, ...]
            add.append(cases.Operand(nm, (nl, *s0.shape), s0.dtype, s0.sharded, stack=srcs, weight=True,
                                     stacked=True))
    tbl = np.asarray(oproj_stage.scale_table(), np.float32)  # eager, on the default (serving) device
    add.append(cases.Operand("s_table", tbl.shape, F32, False, tbl))
    return [o for o in base.operands if o.name not in drop] + add


def mkb_chain_pc(t, cfg, stack=(), nl=1, wdma_at=None, prestage="", oproj_at=None, cands=False):
    """mkb_chain with the load-time operands (precast_operands); `stack` as layers_call(stack=); nl layers per
    call; wdma_at / prestage: Kernel A weight-DMA start (mkb_chain_fn); oproj_at overrides cfg.oproj_at; cands: the
    served candidates form of the fused attention (mkb_chain_fn)."""
    import dataclasses
    if oproj_at:
        cfg = dataclasses.replace(cfg, oproj_at=oproj_at)
    base = mkb_chain(t, cfg)
    base.operands = precast_operands(base, cfg, stack)
    base.name = ("mkb_chain_pc" + ("_stk" if stack else "") + (f"_nl{nl}" if nl != 1 else "")
                 + (f"_w{wdma_at}" if wdma_at else "") + (f"_o{oproj_at}" if oproj_at else "") + ("_pre" + ("" if prestage == "entry" else prestage) if prestage else "") + ("_cands" if cands else ""))
    base.fn = functools.partial(mkb_chain_fn, cfg=cfg, stack=tuple(stack), nl=nl, wdma_at=wdma_at, prestage=prestage,
                                cands=bool(cands))
    return base


_STK = ("o_w", "o_s", "w1", "w2", "s1", "s2")
mkb_chain_pc_stk = functools.partial(mkb_chain_pc, stack=_STK)
# overlap arms (mkb_overlap.md): 2 layers per call; Kernel A weight DMAs from its barrier / AR1 instead of its entry;
# Kernel A weights prestaged by the parent at layer entry / after the indexer.
mkb_chain_pc_nl2 = functools.partial(mkb_chain_pc, nl=2)
mkb_chain_pc_stk_nl2 = functools.partial(mkb_chain_pc, stack=_STK, nl=2)
mkb_chain_pc_stk_wbar = functools.partial(mkb_chain_pc, stack=_STK, wdma_at="bar")
mkb_chain_pc_stk_war1 = functools.partial(mkb_chain_pc, stack=_STK, wdma_at="ar1")
mkb_chain_pc_stk_pre = functools.partial(mkb_chain_pc, stack=_STK, prestage="entry")
mkb_chain_pc_stk_preidx = functools.partial(mkb_chain_pc, stack=_STK, prestage="idx")
mkb_chain_pc_stk_nl2_pre = functools.partial(mkb_chain_pc, stack=_STK, nl=2, prestage="entry")
# 4 layers per call: the 4 scale rows of a call are one cycle (row0 0, 2, 4, 6), so one compiled kernel for L = 28
mkb_chain_pc_stk_nl4 = functools.partial(mkb_chain_pc, stack=_STK, nl=4)
# o_proj weight / scale / table DMA start: after the indexer / at use (default: layer entry)
mkb_chain_pc_stk_oidx = functools.partial(mkb_chain_pc, stack=_STK, oproj_at="idx")
mkb_chain_pc_stk_olate = functools.partial(mkb_chain_pc, stack=_STK, oproj_at="late")
# stacked overlap wins: fewer calls + o_proj DMA after the indexer
mkb_chain_pc_stk_nl2_oidx = functools.partial(mkb_chain_pc, stack=_STK, nl=2, oproj_at="idx")
mkb_chain_pc_stk_nl4_oidx = functools.partial(mkb_chain_pc, stack=_STK, nl=4, oproj_at="idx")
