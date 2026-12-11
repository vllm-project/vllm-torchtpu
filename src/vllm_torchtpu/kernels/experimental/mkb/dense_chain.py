# SPDX-License-Identifier: Apache-2.0
"""WS10 D3 case factories: the dense layers 0-2 of the c16 decode step, served vs MKB (layers_call(moe=DENSE)).

    mb --arms vllm_torchtpu.kernels.experimental.mkb.dense_chain:served_dense,\\
              vllm_torchtpu.kernels.experimental.mkb.dense_chain:mkb_dense \\
       --pairs served_dense:mkb_dense --tokens 8,16,24,32

served_dense (per rank, layers l = 0..L-1, L = min(cfg.layers, 3)): the served program of a dense decoder layer
(model.py MiniMaxM3DecoderLayer.forward, residual-deferred), as JAX on the same kernels / jax_op bodies:
  cases.served_attention (qk_norm_rope -> msa_write_and_candidates_dcp -> rotate -> msa_dcp_fused)
  -> o_proj split-e4m3 partial (quant.py -> fp8_split.split_e4m3_matmul, the served jax_op body)
  -> the served TP all-reduce kernel of the dash env (RowParallelLinear reduce_results; pallas_all_reduce._body:
     tp_all_reduce flat below TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS = 24, tp_all_reduce_hier "full" from 24 rows;
     dense_stage.served_ar_mode)
  -> post_attention_layernorm (ir_ops fused_add_rms_norm, hoisted f32 weight: dense_stage.ref_add_norm)
  -> MiniMaxM3MLP: gate_up split-e4m3 -> SiluAndMulWithClamp -> down split-e4m3 -> the served all-reduce
  -> layer l+1's input_layernorm (fused add) + split-e4m3 qkv (ep_chain.xla_front_fn: the served XLA front; for
     l = 2 this is layer 3's front, the input of the first Kernel A layer).
The activation is the one torch op not reproduced exactly: the served op is SiluAndMulWithClamp.forward_native in
torch on TPU; here it is dense_stage.ref_act (native bf16 jnp ops), or cfg-selected (DENSE_ACT env: a
dense_stage.ACTS name) for the CPU composition test. Which in-kernel form gives the served bits is the D3 TPU item.

mkb_dense: the same operands through ONE layers_call(moe=DENSE, nl = L) (mkb_dense_nl1: one call per layer), with
the WS2 prologue once per step. The caches are written through and returned after an optimization barrier.
T: 8 / 16 / 24 / 32 (T % 8 == 0, the fused DCP stage); the c16 T4 bucket runs the T8 kernel with 4 padding rows
(as the KA / EP segments; served T4 is the unfused path, not modeled here).
"""

import contextlib
import dataclasses
import functools
import os

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from vllm_torchtpu.kernels.experimental.mkb import attn_stage, dense_stage, indexer_loop, layer as ly, prologue
from vllm_torchtpu.kernels.experimental.mkb.layer_adapter import _s_table, write_plan
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused, msa_fp4, msa_write
from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as qnr

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
SWIGLU = (7.0, 1.702, 1.0)  # MiniMax-M3 swiglu_limit / alpha / beta
EPS = 1e-6
DENSE_LAYERS = 3
# The served dash env of the dense layers' all-reduces (/tmp/e2d/db38_desc.txt); the process env overrides it (not
# written to os.environ: other code reads these at trace time).
AR_ENV = {"TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES": "589824", "TPU_TP_PALLAS_ALL_REDUCE_DIRECT_ROWS": "16",
          "TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS": "64", "TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS": "24",
          "TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE": "full", "TPU_TP_PALLAS_ALL_REDUCE_COST_MIN_ROWS": "8",
          "TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS": "64"}


def ar_env():
    return {k: os.environ.get(k, v) for k, v in AR_ENV.items()}


def dense_i(cfg):
    """Per-rank intermediate of the dense MLP: served 1536 (gate_up [6144, 3072], down [1536, 6144] per rank)."""
    return 4 * cfg.is_


def n_layers(cfg):
    return min(cfg.layers, DENSE_LAYERS)


def ar_mode(t, cfg):
    """The served all-reduce protocol at T rows (DENSE_AR env overrides; the 2-rank smoke mesh is always flat)."""
    if os.environ.get("DENSE_AR"):
        return os.environ["DENSE_AR"]
    return dense_stage.served_ar_mode(t, cfg.h, cfg.n, env=ar_env()) if cfg.n == 8 else "flat"


def act_name():
    return os.environ.get("DENSE_ACT", "")


@dataclasses.dataclass(frozen=True)
class _Dev:
    id: int
    coords: tuple
    core_on_chip: int


def hier_table(n):
    """tp_all_reduce_hier.layout_table of the bench mesh: on TPU the mb mesh order (mb._devices: chip coords, then
    core), elsewhere a synthetic 4-chip x 2-core layout in mesh order (mesh index = 2 chip + core)."""
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier
    if n != 8:
        return np.zeros((7, n), np.int32)
    devs = jax.devices()
    if devs[0].platform == "tpu":
        from vllm_torchtpu.kernels.experimental.mkb.tools import mb
        return np.asarray(hier.layout_table(mb._devices(n)), np.int32)
    return np.asarray(hier.layout_table([_Dev(i, ((i // 2) % 2, (i // 2) // 2, 0), i % 2) for i in range(n)]),
                      np.int32)


@contextlib.contextmanager
def _interpret_collectives(on):
    """The served AR kernels in TPU interpret mode (CPU): their pallas_call has no interpret argument."""
    if not on:
        yield
        return
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier
    orig = pl.pallas_call
    flat._call.cache_clear()
    hier._call.cache_clear()
    pl.pallas_call = functools.partial(orig, interpret=pltpu.InterpretParams())
    try:
        yield
    finally:
        pl.pallas_call = orig
        flat._call.cache_clear()
        hier._call.cache_clear()


def served_ar(x, tab, t, cfg):
    """The served TP all-reduce of [T, H] bf16 under the dash env (pallas_all_reduce._body's choice)."""
    from vllm_torchtpu.kernels.collectives import tp_all_reduce as flat
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier
    rank = lax.axis_index("x").astype(I32).reshape(1)
    mode = ar_mode(t, cfg)
    env = ar_env()
    direct = int(env["TPU_TP_PALLAS_ALL_REDUCE_DIRECT_ROWS"])
    with _interpret_collectives(cfg.interpret):
        if mode == "flat":
            return flat.all_reduce(x, rank, cfg.n, direct, int(env["TPU_TP_PALLAS_ALL_REDUCE_COST_MIN_ROWS"]))
        return hier.all_reduce(x, rank, tab, direct, "full" if mode == "hier_full" else "ag")


def served_act(y):
    name = act_name()
    if name:
        return dense_stage.ACTS[name](y, *SWIGLU)
    return dense_stage.ref_act(y, *SWIGLU)


def _w(o, nm, l):
    return o[f"{nm}_{l:02d}"]


def _dense_operands(t, cfg):
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    Op, HQ, D, h = cases.Operand, cases.HQ, cases.D, cfg.h
    nl, i_ = n_layers(cfg), dense_i(cfg)
    meta_ops, pages = cases._meta_operands(t, cfg)
    ops = [Op("qkv", (t, (HQ + 4) * D), BF16, True, cases.normal(1.0), donate=True),
           Op("residual", (t, h), BF16, True, cases.normal(1.0), donate=True)] + meta_ops
    ops.append(Op("ar_tab", (7, cfg.n), I32, False, hier_table(cfg.n)))
    for l in range(nl):
        ops += [Op(f"qkt_{l:02d}", (HQ + 3, D), F32, False, cases.normal(0.1, 1.0)),
                Op(f"wo_{l:02d}", (HQ * D, h), cases.E4M3, True, cases.normal(64.0), weight=True),
                Op(f"so_{l:02d}", (h,), BF16, True, cases.const(2.0 ** -12)),
                Op(f"norm_w_{l:02d}", (h,), F32, False, cases.normal(0.1, 1.0)),
                Op(f"w1_{l:02d}", (h, 2 * i_), cases.E4M3, True, cases.normal(64.0), weight=True),
                Op(f"s1_{l:02d}", (2 * i_,), BF16, True, cases.const(2.0 ** -10)),
                Op(f"w2_{l:02d}", (i_, h), cases.E4M3, True, cases.normal(64.0), weight=True),
                Op(f"s2_{l:02d}", (h,), BF16, True, cases.const(2.0 ** -10)),
                Op(f"nw2_{l:02d}", (h,), F32, False, cases.normal(0.1, 1.0)),
                Op(f"wq_{l:02d}", (h, (HQ + 4) * D), cases.E4M3, True, cases.normal(64.0), weight=True),
                Op(f"sq_{l:02d}", ((HQ + 4) * D,), BF16, True, cases.const(2.0 ** -10))]
        ops += cases._cache_operands(cfg, pages, l)
    from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4 as fp4
    ops.append(Op("scale_00", (pages, fp4.SCALE_ROWS, cases.PAGE), F32, True, cases.uniform(0.02, 0.1),
                  donate=True))  # layers 0-3 share scale page row group 0 (rows 2 (l % 4))
    return ops, pages


DBG = ("attn", "xa") + ly.DENSE_DEBUG  # stage-by-stage compare (last layer), served_dense_dbg vs mkb_dense_dbg


def _kernel_act(y, act, interpret=False):
    """The activation as MKB computes it (dense_stage.ACTS[act] in a Pallas kernel): flagref only."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    vm = pl.BlockSpec(memory_space=pltpu.VMEM)

    def body(y_ref, o_ref):
        o_ref[...] = dense_stage.ACTS[act](y_ref[...], *SWIGLU)
    return pl.pallas_call(body, out_shape=jax.ShapeDtypeStruct((y.shape[0], y.shape[1] // 2), BF16),
                          in_specs=[vm], out_specs=vm, interpret=interpret, name="mkb_dense_act_ref")(y)


def _served_fn(cfg, o, debug=False, flagref=False):
    from vllm_torchtpu.kernels.experimental.mkb import ep_chain
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    from vllm_torchtpu.models.minimax_m3 import fp8_split
    o = dict(o)
    meta = (o["seq_lens"], o["block_tables"], o["cu_q_lens"], o["distribution"])
    qkv, res = o["qkv"], o["residual"]
    t = qkv.shape[0]
    for l in range(n_layers(cfg)):
        att, o[f"kv_{l:02d}"], o[f"idx_{l:02d}"], o["scale_00"] = cases.served_attention(
            qkv, o["cos_sin"], _w(o, "qkt", l), _w(o, "kv", l), _w(o, "idx", l), o["scale_00"], 2 * (l % 4), meta,
            o["hadamard"], cfg)
        xa = cases.o_proj(att, _w(o, "wo", l), _w(o, "so", l))
        ar1 = served_ar(xa, o["ar_tab"], t, cfg)
        if flagref:  # MKB's in-kernel norm / activation bodies as standalone Pallas calls
            xn, res1 = dense_stage.add_norm(ar1, res, _w(o, "norm_w", l), eps=EPS, interpret=cfg.interpret)
        else:
            xn, res1 = dense_stage.ref_add_norm(ar1, res, _w(o, "norm_w", l).reshape(1, -1), EPS)
        y = fp8_split.split_e4m3_matmul(xn, _w(o, "w1", l), _w(o, "s1", l))
        hh = _kernel_act(y, act_name() or "logistic", cfg.interpret) if flagref else served_act(y)
        m = fp8_split.split_e4m3_matmul(hh, _w(o, "w2", l), _w(o, "s2", l))
        ar2 = served_ar(m, o["ar_tab"], t, cfg)
        if flagref:
            xn2, res = dense_stage.add_norm(ar2, res1, _w(o, "nw2", l), eps=EPS, interpret=cfg.interpret)
            qkv = fp8_split.split_e4m3_matmul(xn2, _w(o, "wq", l), _w(o, "sq", l))
        else:
            qkv, res = ep_chain.xla_front_fn(ar2, res1, _w(o, "nw2", l), _w(o, "wq", l), _w(o, "sq", l), EPS)
    out = {"qkv": qkv, "residual": res}
    if debug:
        out.update(attn=att, xa=xa, ar1=ar1, xn=xn, res1=res1, y=y, h=hh, m=m, ar2=ar2)
    out.update({k: o[k] for k in o if k.startswith(("kv_", "idx_", "scale_"))})
    return out


def served_dense(t, cfg):
    """Case factory: the served dense layers 0..L-1 (module docstring)."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    ops, pages = _dense_operands(t, cfg)
    donated = [x.name for x in ops if x.donate]
    return cases.Case(f"served_dense", t, cfg, ops, functools.partial(_served_fn, cfg), tuple(donated),
                      {k: k for k in donated}, compare=tuple(donated), family="dense",
                      meta=dict(layers=n_layers(cfg), pages=pages, ar=ar_mode(t, cfg)))


# ---- MKB ----

def _small(x):
    """A per-layer vector as the [1, X] f32 operand layers_call stages (bf16 scales exact in f32)."""
    return x.reshape(1, -1).astype(F32)


def mkb_dense_fn(o, cfg, *, groups=None, negctl=False, debug=False, **geom_kw):
    """Per rank: the served_dense operands -> its outputs through layers_call(moe=DENSE) calls over `groups` (tuples
    of consecutive layers; default one call over all of them). negctl: layer L-1's gate_up weight columns rolled
    (another column's weights) -> qkv / residual must differ."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import cases
    nl = n_layers(cfg)
    groups = groups or (tuple(range(nl)),)
    qkv, res = o["qkv"], o["residual"]
    t, nq = qkv.shape
    h = cfg.h
    kv0, idx0, sc = o["kv_00"], o["idx_00"], o["scale_00"]
    interpret = cfg.interpret
    dr = cases._dcp_rank()
    sl, bt, cu, dist = o["seq_lens"], o["block_tables"], o["cu_q_lens"], o["distribution"]
    meta = prologue.StepMeta(seq_lens=sl, block_tables=bt, query_start_loc=cu, request_distribution=dist,
                             positions=jnp.zeros((t,), I32), dcp_rank=dr, cos_sin_cache=o["cos_sin"])
    plan = prologue.prologue(meta, T=t, cfg=prologue.PrologueCfg(kv_cache=kv0, index_cache=idx0, dcp=cases.DCP,
                                                                  topk=cases.TOPK, decode_rows=cases.ROWS))
    wpl = write_plan(plan, kv0.shape[0], sl.shape[0])
    if plan.attn_table.shape != plan.table.shape:
        raise NotImplementedError("mkb_dense: one table for the indexer and the fused call (128 | pages_per_seq)")
    pps = bt.shape[0] // sl.shape[0]
    partner, factors = (jnp.asarray(m, BF16) for m in qnr._rope_matrices(cases.D, o["cos_sin"].shape[1]))
    smem = dict(zip(("num_runs", "run_page", "run_lo", "run_hi", "run_tok0"), wpl["tables"]),
                work=plan.work, tile_info=plan.tile_info, seq_pages=plan.seq_pages,
                nwork=plan.nwork, col=plan.col, sp=plan.sp, l0=jnp.zeros((1,), I32))
    names = ("num_runs", "run_page", "run_lo", "run_hi", "run_tok0", "work", "tile_info", "seq_pages", "nwork",
             "col", "sp", "l0")
    me = lax.axis_index("x").reshape(1).astype(I32) if interpret else None
    k0 = jnp.zeros((ly.write_rows(t), 1, cases.D), BF16)
    caches = {}
    for grp in groups:
        wps, fps, pers = [], [], []
        for l in grp:
            row0 = 2 * (l % 4)
            kv, idx = _w(o, "kv", l), _w(o, "idx", l)
            wps.append(msa_write.write_fp4_runs(kv, idx, sc, row0, k0, k0, k0[:, 0], wpl["pages"], wpl["slots"],
                                                max_runs=wpl["max_runs"], parts=True))
            fps.append(msa_dcp_fused.fused_attend_and_merge(
                dr, jnp.zeros((cases.HQ, t, cases.D), BF16), kv, jnp.zeros((t, 1, pps), F32), sl, bt, cu,
                msa_fp4.with_row0(sc, row0), o["hadamard"], axis=attn_stage.dcp_partner("x"), dcp=cases.DCP,
                sm_scale=cases.D ** -0.5, topk=cases.TOPK, from_scores=cases.FROM, parts=True,
                interpret=interpret))
            w1 = _w(o, "w1", l)
            if negctl and l == nl - 1:
                w1 = jnp.roll(w1, 1, axis=1)
            pers.append(dict(qk_tab=_w(o, "qkt", l).astype(F32), kv=kv, idx=idx, sc=sc, o_w=_w(o, "wo", l),
                             o_s=_small(_w(o, "so", l)), norm_w=_small(_w(o, "norm_w", l)), w1=w1,
                             s1=_small(_w(o, "s1", l)), w2=_w(o, "w2", l), s2=_small(_w(o, "s2", l)),
                             nw2=_small(_w(o, "nw2", l)), wq=_w(o, "wq", l), sq=_small(_w(o, "sq", l))))
        isc = indexer_loop.scratch_shapes(idx0.shape, idx0.dtype, plan.table.shape, plan.table.dtype)[0]
        kw = dict(dense_ar=ar_mode(t, cfg), dense_i=dense_i(cfg), swiglu=SWIGLU, tp=cfg.n)
        if act_name():
            kw["dense_act"] = act_name()
        kw.update(geom_kw)
        geom = ly.LayerGeom(t=t, h=h, nq_heads=cases.HQ, d=cases.D, rotary=o["cos_sin"].shape[1], nq=nq,
                            q_pad=plan.q_pad, max_tiles=plan.max_tiles, pages_per_seq=pps, max_runs=wpl["max_runs"],
                            e=cfg.e, oproj_at=getattr(cfg, "oproj_at", "idx"), eps=EPS, **kw)
        call = ly.layers_call(geom, len(grp), write_parts=wps, fused_parts=fps, ka_parts=None, idx_scratch=isc,
                              interpret=interpret, me=me, moe=ly.DENSE, debug=debug)
        smem["l0"] = jnp.full((1,), grp[0], I32)
        shared = dict(qkv=qkv, res=res, cos_sin=o["cos_sin"], partner=partner, factors=factors, table=plan.table,
                      words=plan.words, pos=plan.attn_pos, mask=plan.ka_valid.astype(F32).reshape(t, 1),
                      s_table=o["s_table"] if "s_table" in o else _s_table(interpret))
        qkv, res, *dbg = call(*([] if me is None else [me]), *[smem[n] for n in names], o["ar_tab"], *[shared[n] for n in ly.SHARED],
                        *[p[n] for p in pers for n in ly.DENSE_PER_LAYER])
        cs = [(p["kv"], p["idx"]) for p in pers]
        qkv, res, cs, sc = lax.optimization_barrier((qkv, res, cs, sc))
        for l, (kv, idx) in zip(grp, cs):
            caches[f"kv_{l:02d}"], caches[f"idx_{l:02d}"] = kv, idx
        o = dict(o, **caches)
    out = {"qkv": qkv, "residual": res, "scale_00": sc}
    out.update(caches)
    if debug:
        out.update(zip(ly.DEBUG_OUTPUTS + ly.DENSE_DEBUG, dbg))
    return out


def _mkb_case(t, cfg, name, **kw):
    base = served_dense(t, cfg)
    base.name, base.fn = name, lambda o: mkb_dense_fn(o, cfg, **kw)
    return base


def mkb_dense(t, cfg):
    """Case factory: one layers_call(moe=DENSE) over the dense layers."""
    return _mkb_case(t, cfg, "mkb_dense")


def mkb_dense_nl1(t, cfg):
    """Case factory: one layers_call(moe=DENSE) per dense layer."""
    return _mkb_case(t, cfg, "mkb_dense_nl1", groups=tuple((l,) for l in range(n_layers(cfg))))


def mkb_dense_negctl(t, cfg):
    return _mkb_case(t, cfg, "mkb_dense_negctl", negctl=True)


def mkb_dense_reuse(t, cfg):
    """dense_wq "reuse": the next-qkv weight in the gate_up buffer (9.4 MB less VMEM)."""
    return _mkb_case(t, cfg, "mkb_dense_reuse", dense_wq="reuse")


def mkb_dense_late(t, cfg):
    """dense_w_at "late": the MLP / qkv weight DMAs start after the fused attention (timing arm)."""
    return _mkb_case(t, cfg, "mkb_dense_late", dense_w_at="late")


# In-kernel activation forms (dense_stage.ACTS) against the served case's activation (TPU: which one is bitwise).
def mkb_dense_act_bf16(t, cfg):
    return _mkb_case(t, cfg, "mkb_dense_act_bf16", dense_act="bf16")


def mkb_dense_act_native(t, cfg):
    return _mkb_case(t, cfg, "mkb_dense_act_native", dense_act="native")


def mkb_dense_xp_act(t, cfg):
    """The activation's last product kept in f32 into the down split (XLA excess-precision form)."""
    return _mkb_case(t, cfg, "mkb_dense_xp_act", dense_xp_act=True)


def served_dense_dbg(t, cfg):
    """served_dense + the last layer's stage intermediates (DBG); use --set layers=1 for layer 0."""
    base = served_dense(t, cfg)
    base.name, base.fn = "served_dense_dbg", functools.partial(_served_fn, cfg, debug=True)
    base.compare = tuple(base.compare) + DBG
    return base


def _mkb_dbg(t, cfg, name, **kw):
    base = served_dense(t, cfg)
    base.name, base.fn = name, lambda o: mkb_dense_fn(o, cfg, debug=True, **kw)
    base.compare = tuple(base.compare) + DBG
    return base


def mkb_dense_dbg(t, cfg):
    return _mkb_dbg(t, cfg, "mkb_dense_dbg")


def mkb_dense_dbg_bf16(t, cfg):
    """debug, activation form bf16 (per-op rounding)."""
    return _mkb_dbg(t, cfg, "mkb_dense_dbg_bf16", dense_act="bf16")


def served_dense_flagref(t, cfg):
    """NOT the served truth (rule 1: cannot gate): served_dense with the two add + norms and the activation replaced
    by MKB's own bodies (dense_stage.add_norm_body / ACTS) as standalone Pallas calls; everything else served
    (attention chain, o_proj, AR kernels, fp8_split dots). Isolates the MKB composition from the norm / act forms."""
    base = served_dense(t, cfg)
    base.name, base.fn = "served_dense_flagref", functools.partial(_served_fn, cfg, flagref=True)
    return base


def served_dense_flagref_dbg(t, cfg):
    base = served_dense_dbg(t, cfg)
    base.name, base.fn = "served_dense_flagref_dbg", functools.partial(_served_fn, cfg, debug=True, flagref=True)
    return base
