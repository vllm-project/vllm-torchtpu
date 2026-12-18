# SPDX-License-Identifier: Apache-2.0
"""MKB DCP 4 attention layer (c48 / c56 decode, S4): one served decode attention layer + o_proj as one gridless
parent pallas_call per rank of the 8-rank TP mesh (DCP 4: 2 lanes of 4 consecutive ranks, G = 2 KV heads per
DCP group, 8 query heads and 1 KV head per rank, int4 caches). Attention-only: the output is the o_proj partial
[T, H] (before the TP all-reduce), the operand `ep_layer.ep_moe(xa, ...)` / layers_call's Kernel A tail takes.

Served composition replaced (ops/msa.py decode else-branch at c48 / c56, ATTN_CHAIN.md steps 3-10):
  qk_norm_rope -> gather_group_kv (XLA all-gather of [T / 2, 3, D] over the lane) -> msa_write_and_candidates_dcp
  (write_fp4_runs, index-q rotate, K25 fold, block_scores v3, score-row gather, slot candidates) -> rotate_queries
  -> attend_and_merge = mkb.dcp4_stage (q / candidate gathers, merge, work list, attention, partial exchange,
  LSE merge, unrotate) -> o_proj (T <= FP8_SPLIT_MAX_ROWS: split-e4m3 bf16; above: e4m3_dot.widen_matmul).

Stages in the parent (each the served kernel body through stage.run, except the KV gather, the rotations, the fold
and the split o_proj, which are in-kernel forms of XLA glue):
  1 rope         qk_norm_rope._kernel (q head-major; the served call writes it token-major, same values)
  2 kv gather    barrier round over the lane (own REGULAR semaphore), remote copies of this rank's token half of
                 k / v / index q into slot [KV head] of every lane peer ([G, T, D] each; gather_group_kv's bytes)
  3 write        msa_write.write_fp4_runs(parts) body (`_fp4_kernel_smem`), write-through caches
  4 q rows       index q per head: rotate_stage.rotate_rows (msa_fp4.rotate_queries), then the served fold
                 (fold_index_heads: the K25 one-hot matmul at G T <= 512, else the row gather) by the prologue's
                 fold_src, f32, zero pad rows (scoped with the indexer)
  5 indexer      indexer_loop.block_scores_loop_body with the served plan's own v3 options (c48: 16-row tiles,
                 256-page groups, ds / spread / even, no defer at S48), resident output (scoped)
  6 row gather   scores[i] = out[col_rows[i]] for the G T folded rows (the served compose + col lookup)
  7 candidates   msa_dcp.decode_candidates_parts body over the folded rows, then the packed [T, G 2 topk] layout
  8 rotate q     rotate_rows per query head
  9 stage        dcp4_stage.stage_parts body (its own REGULAR barrier semaphore, lane_axis device ids)
 10 o_proj       split_bf16: oproj_stage.oproj_split(scale="pow2"); widen_kernel: e4m3_dot._widen_kernel body
Caches: write-through (plain ANY inputs written in kernel), pinned to HBM; the CPU interpreter aliases them.
No collective id: every barrier round has its own REGULAR semaphore (a lane barrier never shares one with an
8-rank collective).
"""

import dataclasses
import functools
import os

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental.mkb import dcp4_stage, indexer_loop, oproj_stage, rotate_stage, stage
from vllm_torchtpu.kernels.experimental.mkb.c32_layer import _bytes, hbm_caches
from vllm_torchtpu.models.minimax_m3.kernels import e4m3_dot, msa, msa_dcp, msa_dcp_fused, msa_fp4, msa_write
from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as qnr
from vllm_torchtpu.models.minimax_m3.kernels.msa_write import _hadamard

F32, BF16, I32, E4M3 = jnp.float32, jnp.bfloat16, jnp.int32, jnp.float8_e4m3fn

# debug=True extra outputs (bitwise localization, per rank): rope q [Hl, T, D]; gathered k, v, index q [G, T, D];
# indexer q rows f32 [G T + q_pad, D]; gathered scores f32 [G T, P]; candidates f32 [T, G 2 topk]; rotated q
# [Hl, T, D]; merged attention output bf16 [T, Hl D].
DEBUG_OUTPUTS = ("q", "kg", "vg", "iqg", "qrows", "scores", "cand", "qrot", "attn")
# Stages in order; `upto` stops after one (the later outputs stay zero): stage-by-stage bring-up and AOT.
# AOT only: the parent's vmem_limit_bytes in MiB (bisection to Mosaic's real need; default: the estimate, cap 60).
VMEM_LIMIT_ENV = "MKB_DCP4_VMEM_LIMIT_MIB"
STAGES = ("rope", "kvag", "write", "idx", "cands", "attn", "oproj")


@dataclasses.dataclass(frozen=True)
class Dcp4Geom:
    t: int                 # decode rows (T)
    h: int = 6144          # hidden
    nq_heads: int = 8      # per-rank query heads
    d: int = 128
    rotary: int = 64
    nq: int = 1536         # qkv width per rank (q 1024 + k, v, iq, ik)
    eps: float = 1e-6
    dcp: int = 4
    reps: int = 2          # TP replicas of a KV head (ranks 2h, 2h + 1 of a lane hold KV head h)
    topk: int = 16
    oproj_at: str = "entry"  # o_proj weight DMA start: entry | idx (after the indexer) | late (at o_proj)
    upto: str = "oproj"

    @property
    def g(self):
        return self.dcp // self.reps  # KV heads per DCP group


def oproj_form(t, k, n):
    """The served o_proj form at T rows (oproj_stage.served_oproj_form under the current env), with the
    FP8_WIDEN_LINEARS widening kernel as "widen_kernel" (its body runs in the parent) instead of a refusal."""
    try:
        return oproj_stage.served_oproj_form(t, k, n)
    except NotImplementedError as e:
        if "widen_matmul" in str(e):
            return "widen_kernel"
        raise


def fold_onehot(nrows):
    """The served fold of the folded index rows (msa.fold_index_heads): the K25 one-hot matmul, else the gather."""
    return "fold" in msa.decode_glue_k25() and nrows <= msa._K25_FOLD_MAX_ROWS


def kv_gather(dr_s, srcs, dsts, send, recv, axis, *, dcp, reps, interpret):
    """Stage 2 (gather_group_kv in kernel): this rank (DCP rank r = h reps + j) holds KV head h; its token half j
    of each src [T, D] goes to slot dst[h, half j] [G, T, D] of every rank of the lane, itself included. Returns
    the waits (receives, then this rank's sends). The caller ran the barrier round."""
    me = dr_s[0]
    t = srcs[0].shape[0]
    part = t // reps
    h, j = me // reps, lax.rem(me, reps)
    rows = pl.ds(pl.multiple_of(j * part, 8), part)
    for k in range(1, dcp):
        peer = lax.rem(me + k, dcp)
        for a, (s, dst) in enumerate(zip(srcs, dsts)):
            msa_dcp_fused._remote(s.at[rows], dst.at[h, rows], send.at[a, k], recv.at[a, k], axis, peer,
                                  interpret).start()
    own = [pltpu.make_async_copy(s.at[rows], dst.at[h, rows], send.at[a, 0]) for a, (s, dst) in
           enumerate(zip(srcs, dsts))]
    for c in own:
        c.start()

    def finish():
        for c in own:
            c.wait()
        blk = pl.ds(0, part)
        for k in range(1, dcp):
            for a, (s, dst) in enumerate(zip(srcs, dsts)):
                msa_dcp_fused._wait(dst.at[0, blk], recv.at[a, k])
        for k in range(1, dcp):
            for a, s in enumerate(srcs):
                msa_dcp_fused._wait(s.at[blk], send.at[a, k])
    return finish


def lane_barrier(sem, me, axis, dcp, interpret):
    """One barrier round over this rank's lane (the other dcp - 1 ranks) on `sem` (REGULAR, this stage's own).
    The CPU interpreter runs the ranks in lockstep and has no remote signal: no round there."""
    if interpret:
        return
    for k in range(1, dcp):
        pl.semaphore_signal(sem, inc=1, device_id=msa_dcp_fused._device(axis, lax.rem(me + k, dcp), interpret),
                            device_id_type=pl.DeviceIdType.MESH)
    pl.semaphore_wait(sem, dcp - 1)


def attn_layer(plan, meta, qkv, cos_sin, qk_tab, kv, idx, sc, o_w, o_s, me, dcp_rank, *, row0, geom,
               interpret=False, alias_caches=None, debug=False):
    """One c48 / c56 attention layer + o_proj per rank: plan = prologue.StepPlan (PrologueCfg dcp4, index_heads
    G), meta = (seq_lens, block_tables, cu_q_lens) for the stage parts' statics, qkv [T, nq] bf16, cos_sin [T, 64]
    bf16, qk_tab [11, D] f32, the layer's kv / index / scale caches, o_w e4m3 [Hl D, H], o_s [H] / [1, H] (power of
    two), me i32[1] this TP rank, dcp_rank i32[1] (me % dcp); row0: the layer's static scale row ->
    (xa bf16 [T, H], kv, idx, sc[, *DEBUG_OUTPUTS]). Write-through caches (alias_caches False, the TPU default):
    the returned caches are the inputs, written in place (tie later readers to xa: optimization_barrier)."""
    g = geom
    t, d, hl, dcp, gh = g.t, g.d, g.nq_heads, g.dcp, g.g
    nrows = gh * t
    upto = STAGES.index(g.upto)
    assert plan.num_tokens == t, (plan.num_tokens, t)
    assert plan.fold_src is not None and plan.cand_pos is not None, "prologue: PrologueCfg(dcp4=True, index_heads=G)"
    assert plan.write_fp4 and t % 16 == 0, ("T % 16 == 0: the served fp4 write path", t)
    assert t % (8 * g.reps) == 0, t
    alias = interpret if alias_caches is None else alias_caches
    sl, bt, cu = meta
    page = msa.page_size(kv)
    topk = g.topk
    pages = plan.table.shape[0] // sl.shape[0]

    # ---- stage parts (static bodies; their XLA operands are the prologue's) ----
    zt = jnp.zeros((t,), I32)
    k0 = jnp.zeros((t, gh, d), BF16)
    wp = msa_write.write_fp4_runs(kv, idx, sc, row0, k0, k0, k0[:, 0], zt, zt, max_runs=plan.max_runs, parts=True)
    axis = dcp4_stage.lane_axis("x", dcp)
    sp = dcp4_stage.stage_parts(t, hl, d, BF16, kv, msa_fp4.with_row0(sc, row0), plan.attn_table,
                                gh * 2 * topk, axis=axis, dcp=dcp, sm_scale=d ** -0.5, topk=topk, merge=True,
                                interpret=interpret)
    width = -(-pages // plan.pages_per_step) * plan.pages_per_step  # the indexer's padded pages = scores' columns
    cp = msa_dcp.decode_candidates_parts(nrows, width, block_size=page, topk=topk, init_blocks=0, local_blocks=1,
                                         dcp=dcp, depth=envs.TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS)
    assert cp["pos_lanes"] == plan.cand_pos.shape[1], (cp["pos_lanes"], plan.cand_pos.shape)
    ip = _IdxPlan(plan)
    idx_scratch, v3 = indexer_loop.plan_config(ip, idx.shape, idx.dtype, plan.table.shape, plan.table.dtype)
    idx_out = pltpu.VMEM((plan.max_tiles * plan.block_q, width), F32)
    qrows_shape = pltpu.VMEM((nrows + plan.q_pad, d), F32)
    rope = functools.partial(qnr._kernel, num_heads=hl, num_kv_heads=1, head_dim=d, rotary_dim=g.rotary, eps=g.eps,
                             q_head_major=True, rotate_q=False)
    onehot = fold_onehot(nrows)
    oform = oproj_form(t, hl * d, g.h)
    if oform not in ("split_bf16", "widen_kernel"):
        raise NotImplementedError(f"dcp4 layer: the served o_proj form {oform!r} at T{t} is not mirrored in kernel")
    assert g.oproj_at in ("entry", "idx", "late"), g.oproj_at
    o_s_op = o_s.reshape(-1).astype(BF16) if oform == "widen_kernel" else o_s.reshape(1, -1).astype(F32)

    smem_ops = [me.reshape(1).astype(I32), dcp_rank.reshape(1).astype(I32), plan.num_runs, plan.run_page,
                plan.run_lo, plan.run_hi, plan.run_tok0, plan.work, plan.tile_info, plan.seq_pages, plan.nwork,
                plan.col_rows.astype(I32), plan.fold_src.astype(I32)]
    partner, factors = (jnp.asarray(m, BF16) for m in qnr._rope_matrices(d, g.rotary))
    staged = [qkv, cos_sin, partner, factors, qk_tab.astype(F32), plan.fold_src.reshape(-1, 1).astype(I32),
              plan.cand_pos, plan.local_page, plan.local_limit, plan.base]
    any_ops = [*staged, plan.table, plan.attn_table, *hbm_caches((kv, idx, sc), alias), o_w, o_s_op]
    n_sp, n_staged = len(smem_ops), len(staged)
    cache_at = n_sp + n_staged + 2  # kv, idx, sc operand indices (scalar prefetch included)

    def parent(*refs):
        it = iter(refs)
        take = lambda k: [next(it) for _ in range(k)]  # noqa: E731
        me_s, dr_s = take(2)
        runs_s = take(5)
        work_s, tinfo_s, spages_s, nwork_s, col_s, src_s = take(6)
        staged_h = take(n_staged)
        itab, atab, kv_in, idx_in, sc_in, ow_h, os_h = take(7)
        (xa_out,) = take(1)
        kv_r, idx_r, sc_r = take(3) if alias else (kv_in, idx_in, sc_in)
        dbg_out = take(len(DEBUG_OUTPUTS)) if debug else []
        (aparts_v,) = take(1)  # the stage's attention out (a VMEM output: see the out_specs)
        (qkv_v, cs_v, pa_v, fa_v, qt_v, src_v, cpos_v, lp_v, ll_v, base_v, ssem) = take(n_staged + 1)
        (q_v, k_v, v_v, iq_v, ik_v, kg_v, vg_v, iqg_v, kw_v, vw_v, scores_v, cand_v, qrot_v, attn_v, had_v, xa_v,
         ow_v, os_v, psem, gsend, grecv, bar, osem) = take(23)
        stage_bufs = take(len(stage_scr))
        axis.me_ref = me_s
        st = [pltpu.make_async_copy(src, dst, ssem.at[i]) for i, (src, dst) in enumerate(zip(
            staged_h, (qkv_v, cs_v, pa_v, fa_v, qt_v, src_v, cpos_v, lp_v, ll_v, base_v)))]
        for c in st:
            c.start()
        (w_qkv, w_cs, w_pa, w_fa, w_qt, w_src, w_cpos, w_lp, w_ll, w_base) = st
        pf = [pltpu.make_async_copy(src, dst, psem.at[i]) for i, (src, dst) in enumerate(((ow_h, ow_v), (os_h, os_v)))]
        if g.oproj_at == "entry":
            for c in pf:
                c.start()
        if debug or upto < len(STAGES) - 1:  # bring-up: the outputs of stages not run read as zeros
            for ref in (scores_v, cand_v, kg_v, vg_v, iqg_v, qrot_v, attn_v, xa_v):
                ref[...] = jnp.zeros(ref.shape, ref.dtype)
        hmat = _hadamard(d)
        dbg = {}

        # 1. qk_norm_rope
        for c in (w_qkv, w_cs, w_pa, w_fa, w_qt):
            c.wait()
        stage.run(rope, [qkv_v, cs_v, qt_v, pa_v, fa_v], [q_v, k_v, v_v, iq_v, ik_v], ())
        if upto >= 1:
            # 2. K / V / index q gather over the lane (copies in flight under the q rotation)
            lane_barrier(bar.at[0], dr_s[0], axis, dcp, interpret)
            gather_wait = kv_gather(dr_s, (k_v, v_v, iq_v), (kg_v, vg_v, iqg_v), gsend, grecv, axis, dcp=dcp,
                                    reps=g.reps, interpret=interpret)
            # 8. q rotation (independent of the gather: under it)
            for i in range(hl):
                qrot_v[i] = rotate_stage.rotate_rows(q_v[i], hmat)
            gather_wait()
        if upto >= 2:
            # 3. fp4 KV / index write (write-through: the indexer and the stage read these refs after it)
            for hh in range(gh):
                kw_v[:, hh * d:(hh + 1) * d] = kg_v[hh]
                vw_v[:, hh * d:(hh + 1) * d] = vg_v[hh]
            stage.run(wp["kern"], [kw_v, vw_v, ik_v, kv_r, idx_r, sc_r], [kv_r, idx_r, sc_r], wp["scratch"],
                      lead=tuple(runs_s))
        if upto >= 3:
            # 4. - 6. q rows, indexer (resident scores, scoped together) and the folded rows' score-row gather
            def idx_region(qrows_v, out_v, *scr):
                # index q per head, rotated (bf16, as msa_fp4.rotate_queries), head-major rows h T + t
                rot = jnp.concatenate([rotate_stage.rotate_rows(iqg_v[hh], hmat) for hh in range(gh)], axis=0)
                if onehot:
                    # the served K25 one-hot matmul (one product per row: exact; the columns permuted to the
                    # head-major rows, the same single product)
                    w_src.wait()
                    oh = (src_v[...] == lax.broadcasted_iota(I32, (nrows, nrows), 1)).astype(BF16)
                    qrows_v[pl.ds(0, nrows), :] = jnp.dot(oh, rot, preferred_element_type=F32)
                else:
                    # the served row gather: rot staged in the q rows' f32 tail, then row by row
                    w_src.wait()
                    tail = qrows_v.at[pl.ds(nrows, nrows)] if plan.q_pad >= nrows else None
                    if tail is None:
                        raise NotImplementedError("gather fold: q_pad < G T")
                    tail[...] = rot.astype(F32)

                    def grow(i, carry):
                        qrows_v[pl.ds(i, 1), :] = tail[pl.ds(src_s[i], 1), :]
                        return carry
                    lax.fori_loop(0, nrows, grow, 0)
                qrows_v[pl.ds(nrows, plan.q_pad), :] = jnp.zeros((plan.q_pad, d), F32)
                if debug:
                    dbg["qrows"] = qrows_v
                    cpq = pltpu.make_async_copy(qrows_v, dbg_out[DEBUG_OUTPUTS.index("qrows")], osem.at[1])
                    cpq.start()
                    cpq.wait()
                indexer_loop.block_scores_loop_body(work_s, tinfo_s, spages_s, nwork_s, qrows_v, idx_r, itab,
                                                    out_v, *scr, block_q=plan.block_q, **v3)

                def row(i, carry):
                    scores_v[pl.ds(i, 1), :] = out_v[pl.ds(col_s[i], 1), :]
                    return carry
                lax.fori_loop(0, nrows, row, 0)
            pl.run_scoped(idx_region, qrows_shape, idx_out, *idx_scratch)
        if g.oproj_at == "idx":
            for c in pf:
                c.start()
        if upto >= 4:
            # 7. slot candidates of every folded row, then the packed [T, G 2 topk] (head h in lanes h 2 topk)
            w_cpos.wait()

            def cand_region(packed_v):
                stage.run(cp["kern"], [cpos_v, scores_v], [packed_v], cp["scratch"], lead=(dr_s,))
                for hh in range(gh):
                    cand_v[:, hh * 2 * topk:(hh + 1) * 2 * topk] = packed_v[pl.ds(hh * t, t), :]
            pl.run_scoped(cand_region, pltpu.VMEM((nrows, 2 * topk), F32))
        if upto >= 5:
            # 9. the DCP 4 stage: gathers, merge, work list, attention, partial exchange, LSE merge, unrotate
            for c in (w_lp, w_ll, w_base):
                c.wait()
            had_v[...] = msa_dcp_fused._sylvester(d, BF16)
            kern = functools.partial(sp.kern, barrier_sem=bar.at[1])

            def stage_region(lse_v, bufs=None):
                stage.run(kern, [qrot_v, cand_v, lp_v, ll_v, base_v, atab, kv_r, sc_r, had_v],
                          [attn_v, aparts_v, lse_v], sp.scratch, lead=(dr_s,), bufs=bufs)
            if interpret:  # the interpreter's run_scoped discharge refuses the stage's SMEM writes: parent scratch
                stage_region(stage_bufs[0], stage_bufs[1:])
            else:
                pl.run_scoped(stage_region, lse_shape)
        # 10. o_proj
        if g.oproj_at == "late":
            for c in pf:
                c.start()
        for c in pf:
            c.wait()
        if upto >= 6:
            if oform == "split_bf16":
                xa_v[...] = oproj_stage.oproj_split(attn_v[...], ow_v[...], os_v[...], scale="pow2")
            else:
                e4m3_dot._widen_kernel(attn_v, ow_v, os_v, xa_v)
        outs = [(xa_v, xa_out)]
        if debug:
            dsrc = dict(q=q_v, kg=kg_v, vg=vg_v, iqg=iqg_v, scores=scores_v, cand=cand_v, qrot=qrot_v, attn=attn_v)
            outs += [(dsrc[n], o) for n, o in zip(DEBUG_OUTPUTS, dbg_out) if n in dsrc]
        cps = [pltpu.make_async_copy(src, dst, osem.at[0]) for src, dst in outs]
        for c in cps:
            c.start()
        for c in cps:
            c.wait()

    staged_scratch = [pltpu.VMEM(tuple(x.shape), x.dtype) for x in staged] + [pltpu.SemaphoreType.DMA((n_staged,))]
    persist = [
        pltpu.VMEM((hl, t, d), BF16),                      # q
        *[pltpu.VMEM((t, d), BF16)] * 4,                   # k, v, iq, ik
        *[pltpu.VMEM((gh, t, d), BF16)] * 3,               # gathered k, v, index q
        *[pltpu.VMEM((t, gh * d), BF16)] * 2,              # the write's k / v rows [T, G D]
        pltpu.VMEM((nrows, width), F32),                   # gathered scores
        pltpu.VMEM((t, gh * 2 * topk), F32),               # packed candidates
        pltpu.VMEM((hl, t, d), BF16),                      # rotated q
        pltpu.VMEM((t, hl * d), BF16),                     # attention out
        pltpu.VMEM((d, d), BF16),                          # hadamard (the stage's unrotation)
        pltpu.VMEM((t, g.h), BF16),                        # o_proj out
        pltpu.VMEM(tuple(o_w.shape), o_w.dtype), pltpu.VMEM(tuple(o_s_op.shape), o_s_op.dtype),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((3, dcp)), pltpu.SemaphoreType.DMA((3, dcp)),  # kv gather send / recv
        pltpu.SemaphoreType.REGULAR((2,)),                 # barrier rounds: kv gather, stage
        pltpu.SemaphoreType.DMA((2,)),
    ]
    lse_shape = pltpu.VMEM(tuple(sp.out_shape[2].shape), sp.out_shape[2].dtype)
    stage_scr = [lse_shape, *stage.shapes([], [], sp.scratch)] if interpret else []
    scratch = staged_scratch + persist + stage_scr
    persist_bytes = _bytes(staged) + _bytes(persist)
    idx_bytes = indexer_loop.scratch_shapes(idx.shape, idx.dtype, plan.table.shape, plan.table.dtype,
                                            block_q=plan.block_q, pages_per_step=plan.pages_per_step,
                                            slots=plan.idx_slots, defer=v3["defer"])[1] \
        + _bytes([idx_out, qrows_shape])
    stage_bytes = sp.vmem_bytes
    cand_bytes = cp["vmem_bytes"]
    vmem = min(persist_bytes + max(idx_bytes, stage_bytes, cand_bytes) + (8 << 20), 60 << 20)
    if os.environ.get(VMEM_LIMIT_ENV):  # AOT VMEM bisection only: the smallest limit that compiles
        vmem = int(float(os.environ[VMEM_LIMIT_ENV]) * (1 << 20))

    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    t_out = [jax.ShapeDtypeStruct((t, g.h), BF16)]
    cache_out = len(t_out)
    if alias:
        t_out += [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (kv, idx, sc)]
    if debug:
        dshape = dict(q=(hl, t, d), kg=(gh, t, d), vg=(gh, t, d), iqg=(gh, t, d), qrows=(nrows + plan.q_pad, d),
                      scores=(nrows, width), cand=(t, gh * 2 * topk), qrot=(hl, t, d), attn=(t, hl * d))
        f32 = ("qrows", "scores", "cand")
        t_out += [jax.ShapeDtypeStruct(dshape[n], F32 if n in f32 else BF16) for n in DEBUG_OUTPUTS]
    # The stage's attention output [G Hg, T, D] bf16 (unused after the stage): a VMEM output, not scratch. The served
    # attention body stores 8-row tiles at dynamic offsets, which Mosaic proves aligned in an operand's layout but
    # not in a scratch buffer's (bf16 scratch takes (16, 128) tiles); the standalone stage has it as an output too.
    t_out.append(sp.out_shape[1])
    vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    call = pl.pallas_call(
        parent,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=n_sp, grid=(1,), in_specs=[anyspec] * len(any_ops),
            out_specs=[anyspec] * (len(t_out) - 1) + [vmem_spec], scratch_shapes=scratch),
        out_shape=t_out,
        input_output_aliases={cache_at + i: cache_out + i for i in range(3)} if alias else {},
        # No stage uses the call's barrier semaphore (each has its own REGULAR one), so no collective id.
        compiler_params=pltpu.CompilerParams(collective_id=None, vmem_limit_bytes=vmem,
                                             disable_bounds_checks=True, disable_semaphore_checks=True),
        interpret=True if interpret else False,
        name=f"mkb_dcp4_attn-t{t}",
    )
    res = call(*smem_ops, *any_ops)[:-1]
    xa, rest = res[0], list(res[1:])
    caches = rest[:3] if alias else [kv, idx, sc]
    dbg = rest[3:] if alias else rest
    return (xa, *caches, *dbg)


class _IdxPlan:
    """The StepPlan's indexer statics in the shape indexer_loop.plan_config reads (a class plan's plan_only)."""

    def __init__(self, plan):
        if not plan.idx_opts or not plan.idx_slots:
            raise ValueError("prologue: the plan carries no small-class v3 options (PrologueCfg dcp4)")
        self.v3_options = plan.idx_opts
        self.block_q = plan.block_q
        self.pages_per_step = plan.pages_per_step
        self.slots = plan.idx_slots

