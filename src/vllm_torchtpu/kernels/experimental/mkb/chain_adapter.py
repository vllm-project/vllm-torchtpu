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
from vllm_torchtpu.kernels.experimental.mkb.layer_adapter import _ka_parts, _s_table
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused, msa_fp4, msa_write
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
def _layer_jit(cfg, row0, interpret):
    """jit(one MKB layer at static scale row0): (smem, shared, per, stacked, meta) pytrees -> (qkv, residual)."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases

    def f(smem, shared, per, stacked, meta):
        kv, idx, sc = per["kv"], per["idx"], per["sc"]
        t, nq = shared["qkv"].shape
        sl, bt, cu, dr = meta["sl"], meta["bt"], meta["cu"], meta["dr"]
        pps = bt.shape[0] // sl.shape[0]
        max_runs = smem["run_page"].shape[0]
        k0 = jnp.zeros((ly.write_rows(t), 1, cases.D), BF16)
        wp = msa_write.write_fp4_runs(kv, idx, sc, row0, k0, k0, k0[:, 0], meta["pages"], meta["slots"],
                                      max_runs=max_runs, parts=True)
        fp = msa_dcp_fused.fused_attend_and_merge(
            dr, jnp.zeros((cases.HQ, t, cases.D), BF16), kv, jnp.zeros((t, 1, pps), F32), sl, bt, cu,
            msa_fp4.with_row0(sc, row0), meta["hadamard"], axis=attn_stage.dcp_partner("x"), dcp=cases.DCP,
            sm_scale=cases.D ** -0.5, topk=cases.TOPK, from_scores=cases.FROM, parts=True, interpret=interpret)
        kp = _ka_parts(cfg, t, nq, interpret)
        table = shared["table"]
        isc = indexer_loop.scratch_shapes(idx.shape, idx.dtype, table.shape, table.dtype)[0]
        geom = ly.LayerGeom(t=t, h=cfg.h, nq_heads=cases.HQ, d=cases.D, rotary=shared["cos_sin"].shape[1], nq=nq,
                            q_pad=meta["q_pad"].shape[0], max_tiles=meta["max_tiles"].shape[0], pages_per_seq=pps,
                            max_runs=max_runs, e=cfg.e, is2=2 * cfg.is_,
                            oproj_at=getattr(cfg, "oproj_at", "entry"))
        me = lax.axis_index("x").reshape(1).astype(I32) if interpret else None
        call = ly.layers_call(geom, 1, write_parts=[wp], fused_parts=[fp], ka_parts=kp, idx_scratch=isc,
                              interpret=interpret, me=me)
        q2, r2 = call(*[smem[n] for n in SMEM_NAMES], smem["l0"], *[shared[n] for n in ly.SHARED],
                      *[per[n] for n in ly.PER_LAYER], *[stacked[n] for n in ly.STACKED])
        return q2, r2

    return jax.jit(f)


def mkb_chain_fn(ops, cfg):
    """Per rank: the served_layer (L = cfg.layers) operands with stacked gate_w / tw / ts -> its outputs."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    nl = cfg.layers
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
                  pos=plan.attn_pos, mask=plan.ka_valid.astype(F32).reshape(t, 1), s_table=_s_table(interpret))
    # Static geometry rides as the shapes of dummy arrays (jit-cache friendly; DCE'd).
    jmeta = dict(sl=sl, bt=bt, cu=cu, dr=dr, pages=wpl["pages"], slots=wpl["slots"], hadamard=ops["hadamard"],
                 q_pad=jnp.zeros((plan.q_pad,), I32), max_tiles=jnp.zeros((plan.max_tiles,), I32))
    stacked = dict(tw=ops["tw"], ts=ops["ts"])
    out = {}
    for l in range(nl):
        lid = cfg.first_layer + l
        sn = cases._scale_name(cfg, l)
        w = lambda nm: ops[f"{nm}_{l:02d}"]  # noqa: E731,B023
        per = dict(qk_tab=w("qkt").astype(F32), kv=w("kv"), idx=w("idx"), sc=ops[sn], o_w=w("wo"),
                   o_s=w("so").reshape(1, h).astype(F32), norm_w=w("norm_w").reshape(1, h).astype(F32),
                   bias=w("bias").reshape(1, -1).astype(F32), s1=w("sh_s1").reshape(1, -1).astype(F32),
                   s2=w("sh_s2").reshape(1, h).astype(F32), w1=w("sh_w1"), w2=w("sh_w2"),
                   nw2=w("nw2").reshape(1, h).astype(F32), wq=w("wq"), sq=w("sq").reshape(1, -1).astype(F32),
                   gate_w=w("gate_w"))
        sm = dict(smem, l0=jnp.full((1,), l, I32))
        qkv, res = _layer_jit(cfg, 2 * (lid % 4), bool(interpret))(sm, dict(shared, qkv=qkv, res=res), per,
                                                                   stacked, jmeta)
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
