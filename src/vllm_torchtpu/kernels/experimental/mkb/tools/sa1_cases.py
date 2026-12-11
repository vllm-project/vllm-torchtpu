# SPDX-License-Identifier: Apache-2.0
"""SA1 all-conc AOT feasibility cases (allconc_aot.md): Tier A = the attention-only MKB layer call.

attn_only(T, cfg): one layers_call(moe=layer.ATTN) (DESIGN.md "Tier A contract") on the served_layer (L = 1)
operands: qk_norm_rope -> fp4 write -> rotations -> indexer loop -> fused DCP attention -> o_proj; outputs the
o_proj partial [T, H] (the served MoE op's input) and the caches (write-through). Same operand mapping as
layer_adapter.mkb_layer.

    aot_sweep --case vllm_torchtpu.kernels.experimental.mkb.tools.sa1_cases:attn_only --set layers=1 --tokens ...
"""

import jax.numpy as jnp
from jax import lax

from vllm_torchtpu.kernels.experimental.mkb import attn_stage, indexer_loop, layer as ly, layer_adapter as la, prologue
from vllm_torchtpu.kernels.experimental.mkb.tools import cases
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp_fused, msa_fp4, msa_write
from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as qnr

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32


def _attn_fn(cfg, ops):
    l, lid = 0, cfg.first_layer
    row0 = 2 * (lid % 4)
    sn = cases._scale_name(cfg, l)
    w = lambda nm: ops[f"{nm}_{l:02d}"]  # noqa: E731
    qkv, res = ops["qkv"], ops["residual"]
    t, nq = qkv.shape
    kv, idx, sc = w("kv"), w("idx"), ops[sn]
    dr = cases._dcp_rank()
    sl, bt, cu, dist = ops["seq_lens"], ops["block_tables"], ops["cu_q_lens"], ops["distribution"]
    meta = prologue.StepMeta(seq_lens=sl, block_tables=bt, query_start_loc=cu, request_distribution=dist,
                             positions=jnp.zeros((t,), I32), dcp_rank=dr, cos_sin_cache=ops["cos_sin"])
    plan = prologue.prologue(meta, T=t, cfg=prologue.PrologueCfg(kv_cache=kv, index_cache=idx, dcp=cases.DCP,
                                                                  topk=cases.TOPK, decode_rows=cases.ROWS))
    wpl = la.write_plan(plan, kv.shape[0], sl.shape[0])
    pps = bt.shape[0] // sl.shape[0]
    k0 = jnp.zeros((ly.write_rows(t), 1, cases.D), BF16)
    wp = msa_write.write_fp4_runs(kv, idx, sc, row0, k0, k0, k0[:, 0], wpl["pages"], wpl["slots"],
                                  max_runs=wpl["max_runs"], parts=True)
    fp = msa_dcp_fused.fused_attend_and_merge(
        dr, jnp.zeros((cases.HQ, t, cases.D), BF16), kv, jnp.zeros((t, 1, pps), F32), sl, bt, cu,
        msa_fp4.with_row0(sc, row0), ops["hadamard"], axis=attn_stage.dcp_partner("x"), dcp=cases.DCP,
        sm_scale=cases.D ** -0.5, topk=cases.TOPK, from_scores=cases.FROM, parts=True, interpret=cfg.interpret)
    isc = indexer_loop.scratch_shapes(idx.shape, idx.dtype, plan.table.shape, plan.table.dtype)[0]
    geom = ly.LayerGeom(t=t, h=cfg.h, nq_heads=cases.HQ, d=cases.D, rotary=ops["cos_sin"].shape[1], nq=nq,
                        q_pad=plan.q_pad, max_tiles=plan.max_tiles, pages_per_seq=pps, max_runs=wpl["max_runs"],
                        e=cfg.e, is2=2 * cfg.is_)
    call = ly.layers_call(geom, 1, write_parts=[wp], fused_parts=[fp], ka_parts=None, idx_scratch=isc, moe=ly.ATTN)
    partner, factors = (jnp.asarray(m, BF16) for m in qnr._rope_matrices(cases.D, ops["cos_sin"].shape[1]))
    smem = dict(zip(("num_runs", "run_page", "run_lo", "run_hi", "run_tok0"), wpl["tables"]),
                work=plan.work, tile_info=plan.tile_info, seq_pages=plan.seq_pages,
                nwork=plan.nwork, col=plan.col, sp=plan.sp, l0=jnp.zeros((1,), I32))
    shared = dict(qkv=qkv, res=res, cos_sin=ops["cos_sin"], partner=partner, factors=factors, table=plan.table,
                  words=plan.words, pos=plan.attn_pos, mask=plan.ka_valid.astype(F32).reshape(t, 1),
                  s_table=la._s_table(cfg.interpret))
    per = dict(qk_tab=w("qkt").astype(F32), kv=kv, idx=idx, sc=sc, o_w=w("wo"),
               o_s=w("so").reshape(1, -1).astype(F32))
    names = ("num_runs", "run_page", "run_lo", "run_hi", "run_tok0", "work", "tile_info", "seq_pages", "nwork",
             "col", "sp", "l0")
    per_n, _ = ly.operand_groups(ly.ATTN)
    xa, r2 = call(*[smem[n] for n in names], *[shared[n] for n in ly.SHARED], *[per[n] for n in per_n])
    xa, r2, kv, idx, sc = lax.optimization_barrier((xa, r2, kv, idx, sc))
    return {"xa": xa, f"kv_{l:02d}": kv, f"idx_{l:02d}": idx, sn: sc}


def attn_only(t, cfg):
    base = cases.served_layer(t, cfg, layers=1)
    base.name = "mkb_attn_only"
    base.fn = lambda o: _attn_fn(cfg, o)
    caches = [x.name for x in base.operands if x.donate and x.name not in ("qkv", "residual")]
    base.outputs = tuple(caches) + ("xa",)
    base.carry = {k: k for k in caches}
    base.compare = ("xa",)
    return base


# ---- VMEM probe: SA1_VMEM_LIMIT_MIB overrides the MKB parent call's scoped VMEM limit (stage kernels untouched) ----
def _install_vmem_override():
    import dataclasses
    import os

    if getattr(ly, "_sa1_pl", None):
        return
    real = ly.pl

    class _PL:
        def __getattr__(self, k):
            return getattr(real, k)

        @staticmethod
        def pallas_call(*a, compiler_params=None, **k):
            mib = os.environ.get("SA1_VMEM_LIMIT_MIB")
            if compiler_params is not None and mib:
                compiler_params = dataclasses.replace(compiler_params, vmem_limit_bytes=int(float(mib) * 2**20))
            return real.pallas_call(*a, compiler_params=compiler_params, **k)

    ly._sa1_pl = real
    ly.pl = _PL()


_install_vmem_override()


# ---- stage VMEM log: SA1_STAGE_LOG=<file> appends the declared VMEM of each stage of every layers_call traced ----
def _vbytes(scratch):
    import numpy as np
    tot = 0
    for s in scratch or ():
        shp, dt = getattr(s, "shape", None), getattr(s, "dtype", None)
        ms = str(getattr(s, "memory_space", ""))
        if shp is None or dt is None or "SMEM" in ms.upper() or "smem" in ms:
            continue
        if "VMEM" not in ms.upper() and "vmem" not in ms:
            continue
        tot += int(np.prod(shp)) * jnp.dtype(dt).itemsize
    return tot


def _persistent(g, tw):
    t, h, d, hl = g.t, g.h, g.d, g.nq_heads
    b = 2 * (hl * t * d) * 2 + 4 * t * d * 2 + (t + g.q_pad) * d * 4 + t * g.pages_per_seq * 4 + t * hl * d * 2
    b += 3 * t * h * 2 + t * g.nq * 2 + hl * d * h + h * 4 + 768 * 4
    b += t * g.rotary * 2 + d * d * 2 + 2 * g.rotary * d * 2 + t * 3 * 4 + 128 * 4 + t * 4 + 11 * d * 4
    b += h * 4 + g.e * 4 + g.is2 * 4 + 2 * h * 4 + g.nq * 4 + (3 * tw * d * 2 if tw != t else 0)
    return b


def _install_stage_log():
    import json
    import os

    if getattr(ly, "_sa1_lc", None):
        return
    real = ly.layers_call

    def wrapped(geom, nl, *, write_parts, fused_parts, ka_parts, idx_scratch, **kw):
        path = os.environ.get("SA1_STAGE_LOG")
        if not path:
            return real(geom, nl, write_parts=write_parts, fused_parts=fused_parts, ka_parts=ka_parts,
                        idx_scratch=idx_scratch, **kw)
        moe = kw.get("moe")
        tw = int(write_parts[0]["inputs"][0].shape[0])
        rec = dict(t=geom.t, kind="attn" if moe == ly.ATTN else ("ka" if moe is None else "ep"),
                   persistent=_persistent(geom, tw),
                   write=_vbytes(write_parts[0]["scratch"]),
                   idx=geom.max_tiles * 8 * geom.pages_per_seq * 4 + _vbytes(idx_scratch),
                   fused_scratch=_vbytes(fused_parts[0].scratch), fused_limit=int(fused_parts[0].vmem_limit),
                   max_tiles=geom.max_tiles, q_pad=geom.q_pad)
        if moe is None:
            rec["ka_used"] = int(ka_parts.vmem_used)
        elif moe != ly.ATTN:
            rec["ka_used"] = int(moe.ka_parts.vmem_used)
            rec["ep_stream"] = int(moe.sparts["vmem_bytes"])
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return real(geom, nl, write_parts=write_parts, fused_parts=fused_parts, ka_parts=ka_parts,
                    idx_scratch=idx_scratch, **kw)

    ly._sa1_lc = real
    ly.layers_call = wrapped


_install_stage_log()
