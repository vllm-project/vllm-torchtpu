# SPDX-License-Identifier: Apache-2.0
"""MKB c32 NON-split attention layer (bench arm `mkb_c32_nsx`, mkb.c32_attn): the served c32 non-split decode
attention (mkb.c32_attn.served_c32_nosplit: msa_dcp.msa_write_and_candidates_dcp -> rotate_queries -> fused DCP
attention over merged [T, 2K] candidates -> o_proj) as one gridless parent pallas_call (grid=(1,)) per layer, per
rank of the 8-rank TP mesh (DCP 2), under the served c32 env and fused opt.

It is mkb.c32_layer.c32_split_layer without the split: no index-q group gather, no fold, no parts all-to-all. The
rank scores its own index head (one head, 8 rows per request: block_q 8, the served transposed_tile_q) over all of
its pages (local lens of rank of DCP 2, the full block table, scores [T, P] with P = pages_per_seq), picks its
candidates (decode_candidates_parts of T rows, rank = dcp rank, dcp 2) and hands them to the fused body as the
served call gets them (2-D [T, 2K]: "ip" reads 3-D parts only, so it is inert here, as in the served call).

Stages (each a served body through stage.run, except the rotations and o_proj, the c16 / c32 MKB in-kernel forms):
  0 entry       async copies of the small operands, each waited before first use
  1 rope        qk_norm_rope._kernel (rotate_q=False)
  2 write       msa_write.write_fp4_runs(parts) body (`_fp4_kernel_smem`), write-through caches
  3 q rows      rotate_rows(iq) (bf16, as msa_fp4.rotate_queries), f32, zero pad rows
  4 indexer     indexer_loop.block_scores_loop_body (served _kernel_v3 per work item), resident scores
  5 row gather  scores[i] = out[col[i]] for the T rows (block_scores' small_only)
  (o_proj weight DMA start)
  6 candidates  msa_dcp.decode_candidates_parts body (rank of DCP 2)
  7 rotate q    rotate_rows per query head
  8 fused       msa_dcp_fused.fused_attend_and_merge(parts) body, cand [T, 2K], REGULAR barrier semaphore
  9 o_proj      oproj_stage.oproj_split (bucket's served split form) or, above FP8_SPLIT_MAX_ROWS, the served XLA
                widen o_proj after the call

Decode only, small class only: the plan raises unless every request has <= block_q rows' worth of tiles in the
small class (decode_rows <= 128 here: always at c32), and returns small_ok for a runtime check (T > 128 compiles the
served lax.cond on any(is_large); a mixed step with a long request needs c32_layer's fallback pattern).
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental.mkb import attn_stage, indexer_loop, oproj_stage, rotate_stage, stage
from vllm_torchtpu.kernels.experimental.mkb.c32_layer import _bytes, hbm_caches
from vllm_torchtpu.kernels.experimental.mkb.layer import barrier
from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_dcp, msa_dcp_fused, msa_fp4, msa_indexer, msa_write
from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as qnr
from vllm_torchtpu.models.minimax_m3.kernels.msa_write import _hadamard

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
DEBUG_OUTPUTS = ("qrows", "cand", "attn")


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class NsPlan:
    """Layer-invariant operands of one c32 non-split decode step (pytree; static fields are meta)."""

    rank: jax.Array  # i32[1] dcp rank (candidates)
    runs: tuple  # write_fp4_runs' 5 SMEM run tables
    work: jax.Array
    tile_info: jax.Array
    seq_pages: jax.Array
    nwork: jax.Array
    itable: jax.Array  # the indexer's flat table
    col: jax.Array  # i32[T] score row of each token
    cand_pos: jax.Array  # i32[1, pos_lanes] pos, lanes past T = -page
    fsp: tuple  # fused (rank i32[1], zeros i32[2], zeros i32[1])
    local_page: jax.Array
    local_limit: jax.Array
    base: jax.Array
    atable: jax.Array
    hadamard: jax.Array
    small_ok: jax.Array  # bool[]
    num_tokens: int = dataclasses.field(metadata=dict(static=True), default=0)
    max_runs: int = dataclasses.field(metadata=dict(static=True), default=0)
    max_tiles: int = dataclasses.field(metadata=dict(static=True), default=0)
    block_q: int = dataclasses.field(metadata=dict(static=True), default=0)
    pages_per_step: int = dataclasses.field(metadata=dict(static=True), default=0)
    slots: int = dataclasses.field(metadata=dict(static=True), default=0)
    q_pad: int = dataclasses.field(metadata=dict(static=True), default=0)
    width: int = dataclasses.field(metadata=dict(static=True), default=0)
    v3_options: tuple = dataclasses.field(metadata=dict(static=True), default=())

    def v3_kwargs(self) -> dict:
        return dict(self.v3_options)


# The small class takes requests of at most this many folded index rows (msa_indexer class plan, decode tiles).
LARGE_CLASS_ROWS = 128

def ns_prologue(seq_lens, block_tables, cu_q_lens, distribution, hadamard, *, num_tokens, dcp_rank, kv_cache,
                index_cache, scale_cache, dcp=2, topk=16, decode_rows=8, q_heads=8, fused_axis=None):
    """The layer-invariant operands of a c32 non-split decode step (msa_write_and_candidates_dcp's chain with one
    index head + fused_attend_and_merge's operands), from the served helpers."""
    t = num_tokens
    max_num_seqs = seq_lens.shape[0]
    block_size = msa.page_size(kv_cache)
    if t % 16 or not msa._runs_in_kernel(t):
        raise ValueError(f"ns_prologue: the fp4 write path of whole 16-row tiles, got T={t}")
    if msa_indexer.is_prefill_step(t, max_num_seqs, decode_rows) or decode_rows > msa_indexer.DEFAULT_BLOCK_Q:
        raise ValueError(f"ns_prologue: decode steps only (T={t}, decode_rows={decode_rows}, S={max_num_seqs})")
    dr = msa_dcp.rank_array(dcp_rank)
    seq_id, pos, valid = msa.token_positions(t, seq_lens, cu_q_lens)
    pages = msa_dcp.owner_pages(block_tables.reshape(max_num_seqs, -1), seq_id, pos, valid, block_size=block_size,
                                rank=dr[0], dcp=dcp)
    max_runs = msa_write.max_write_runs(t, max_num_seqs, block_size)
    num_runs, *run_tables = msa_write.token_runs(pages, pos % block_size, kv_cache.shape[0], max_runs)
    runs = (jnp.reshape(num_runs, (1,)).astype(I32), *run_tables)

    # indexer: candidates_dcp (num_heads 1) -> msa._block_scores -> msa_indexer.block_scores -> class_plan.small
    lens = msa_dcp.local_seq_lens(seq_lens, block_size=block_size, rank=dr[0], dcp=dcp)
    plan = msa_indexer.class_plan(
        jnp.zeros((t, 1, index_cache.shape[-1]), BF16), index_cache, lens, block_tables, cu_q_lens, distribution[2],
        **msa.block_score_options(1), scale_cache=scale_cache, scale_row=msa_fp4.index_scale_row(1),
        fp8_q=msa_indexer.fp8_queries_enabled())
    if not plan.token_major:
        raise NotImplementedError("ns_prologue: token-major small tiles only")
    ip = plan.small(plan_only=True)
    if ip.v3_options is None:
        raise NotImplementedError("ns_prologue: table-runs decode tiles only")
    v3_options = ip.v3_options
    if not dict(v3_options).get("defer"):
        # The served call drops "defer" when its output exceeds msa_indexer._DEFER_MAX_OUT_BYTES (10 MiB: T >= 160
        # here) and stores each chunk's maxima through the pipelined output instead. The gridless loop needs the
        # resident output: the deferred form keeps the same per-lane maxima pending and stores them at the flush.
        # A max is exact (order-free), so the scores should be the same bits; the bitwise pair checks it.
        v3_options = tuple(sorted({**dict(v3_options), "defer": True}.items()))
    padded = -(-ip.pages_per_seq // ip.pages_per_step) * ip.pages_per_step
    width = max(padded, plan.large_pages)
    if width != padded:
        raise NotImplementedError(f"ns_prologue: served scores width {width} != small width {padded}")
    pos_lanes = -(-t // msa_dcp._SLOT_ROWS) * msa_dcp._SLOT_ROWS
    cand_pos = jnp.pad(pos, (0, pos_lanes - t), constant_values=-block_size)[None]

    fp = msa_dcp_fused.fused_attend_and_merge(
        dr, jnp.zeros((q_heads, t, index_cache.shape[-1]), BF16), kv_cache, jnp.zeros((t, 2 * topk), F32),
        seq_lens, block_tables, cu_q_lens, msa_fp4.with_row0(scale_cache, 0), hadamard, axis=fused_axis or "x",
        dcp=dcp, sm_scale=1.0, topk=topk, parts=True)
    if fp.num_sp != 3 or len(fp.operands) != 12:
        raise NotImplementedError(f"ns_prologue: fused streamed-rows fp4 operands, got {fp.num_sp} / "
                                  f"{len(fp.operands)}")
    rank_sp, zeros2, zeros1, _, _, local_page, local_limit, base, atable, _, _, had = fp.operands
    return NsPlan(
        rank=dr.astype(I32), runs=runs, work=ip.work, tile_info=ip.tile_info, seq_pages=ip.seq_pages,
        nwork=ip.nwork, itable=ip.table, col=ip.col.astype(I32), cand_pos=cand_pos.astype(I32),
        fsp=(rank_sp, zeros2, zeros1), local_page=local_page, local_limit=local_limit, base=base, atable=atable,
        hadamard=had, small_ok=jnp.logical_not(jnp.any(plan.is_large)), num_tokens=t, max_runs=max_runs,
        max_tiles=ip.max_tiles, block_q=ip.block_q, pages_per_step=ip.pages_per_step, slots=ip.slots,
        q_pad=ip.q_pad, width=width, v3_options=v3_options)


def c32_ns_layer(plan, meta, qkv, cos_sin, qk_tab, kv, idx, sc, o_w, o_s, s_table, me, *, row0, geom,
                 interpret=False, alias_caches=None, debug=False):
    """One c32 non-split attention layer + o_proj per rank (arguments as c32_layer.c32_split_layer, plan: NsPlan)
    -> (xa, kv, idx, sc[, *DEBUG_OUTPUTS])."""
    g = geom
    t, d, hl = g.t, g.d, g.nq_heads
    assert plan.num_tokens == t, (plan.num_tokens, t)
    alias = interpret if alias_caches is None else alias_caches
    sl, bt, cu = meta
    page = msa.page_size(kv)
    topk = g.topk

    zt = jnp.zeros((t,), I32)
    k0 = jnp.zeros((t, 1, d), BF16)
    wp = msa_write.write_fp4_runs(kv, idx, sc, row0, k0, k0, k0[:, 0], zt, zt, max_runs=plan.max_runs, parts=True)
    axis = attn_stage.dcp_partner("x")
    fp = msa_dcp_fused.fused_attend_and_merge(
        plan.fsp[0], jnp.zeros((hl, t, d), BF16), kv, jnp.zeros((t, 2 * topk), F32), sl, bt, cu,
        msa_fp4.with_row0(sc, row0), plan.hadamard, axis=axis, dcp=g.dcp, sm_scale=d ** -0.5, topk=topk,
        interpret=interpret, parts=True)
    assert fp.num_sp == 3 and len(fp.operands) == 12, (fp.num_sp, len(fp.operands))
    cp = msa_dcp.decode_candidates_parts(t, plan.width, block_size=page, topk=topk, init_blocks=0, local_blocks=1,
                                         dcp=g.dcp, depth=envs.TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS)
    assert cp["pos_lanes"] == plan.cand_pos.shape[1], (cp["pos_lanes"], plan.cand_pos.shape)
    idx_scratch, idx_scr_bytes = indexer_loop.scratch_shapes(
        idx.shape, idx.dtype, plan.itable.shape, plan.itable.dtype, block_q=plan.block_q,
        pages_per_step=plan.pages_per_step, slots=plan.slots)
    idx_out = pltpu.VMEM((plan.max_tiles * plan.block_q, plan.width), F32)
    rope = functools.partial(qnr._kernel, num_heads=hl, num_kv_heads=1, head_dim=d, rotary_dim=g.rotary, eps=g.eps,
                             q_head_major=True, rotate_q=False)
    fused_bufs = stage.shapes([], [], fp.scratch) if interpret else []
    v3 = plan.v3_kwargs()
    oproj_at = g.oproj_at
    assert oproj_at in ("entry", "idx", "late"), oproj_at
    oform = oproj_stage.served_oproj_form(t, hl * d, g.h)
    oscale = oproj_stage.kernel_scale(oform)
    in_kernel = oscale is not None

    smem_ops = [me.reshape(1).astype(I32), plan.rank, *plan.runs, plan.work, plan.tile_info, plan.seq_pages,
                plan.nwork, plan.col, *plan.fsp]
    partner, factors = (jnp.asarray(m, BF16) for m in qnr._rope_matrices(d, g.rotary))
    staged = [qkv, cos_sin, partner, factors, qk_tab.astype(F32), plan.cand_pos, plan.local_page, plan.local_limit,
              plan.base, plan.hadamard]
    any_ops = [*staged, plan.itable, plan.atable, *hbm_caches((kv, idx, sc), alias), o_w,
               o_s.reshape(1, -1).astype(F32), s_table]
    n_sp, n_staged = len(smem_ops), len(staged)
    cache_at = n_sp + n_staged + 2

    def parent(*refs):
        it = iter(refs)
        take = lambda k: [next(it) for _ in range(k)]  # noqa: E731
        me_s, rank_s = take(2)
        runs_s = take(5)
        work_s, tinfo_s, spages_s, nwork_s, col_s = take(5)
        fsp = take(3)
        staged_h = take(n_staged)
        itab, atab, kv_in, idx_in, sc_in, ow_h, os_h, tab_h = take(8)
        (xa_out,) = take(1)
        kv_r, idx_r, sc_r = take(3) if alias else (kv_in, idx_in, sc_in)
        dbg_out = take(len(DEBUG_OUTPUTS)) if debug else []
        (qkv_v, cs_v, pa_v, fa_v, qt_v, cpos_v, lp_v, ll_v, base_v, had_v, ssem) = take(n_staged + 1)
        (q_v, k_v, v_v, iq_v, ik_v, qrows_v, scores_v, cand_v, qrot_v, attn_v, xa_v, ow_v, os_v, tab_v, psem, bar,
         osem) = take(17)
        fbufs = take(len(fused_bufs)) if interpret else None

        st = [pltpu.make_async_copy(src, dst, ssem.at[i]) for i, (src, dst) in enumerate(zip(
            staged_h, (qkv_v, cs_v, pa_v, fa_v, qt_v, cpos_v, lp_v, ll_v, base_v, had_v)))]
        for c in st:
            c.start()
        (w_qkv, w_cs, w_pa, w_fa, w_qt, w_cpos, w_lp, w_ll, w_base, w_had) = st
        pf = [pltpu.make_async_copy(src, dst, psem.at[i]) for i, (src, dst) in
              enumerate(((ow_h, ow_v), (os_h, os_v), (tab_h, tab_v)))] if in_kernel else []
        if oproj_at == "entry":
            for c in pf:
                c.start()
        axis.me_ref = me_s
        hmat = _hadamard(d)

        # 1. qk_norm_rope
        for c in (w_qkv, w_cs, w_pa, w_fa, w_qt):
            c.wait()
        stage.run(rope, [qkv_v, cs_v, qt_v, pa_v, fa_v], [q_v, k_v, v_v, iq_v, ik_v], ())
        # 2. fp4 KV / index write (write-through)
        stage.run(wp["kern"], [k_v, v_v, ik_v, kv_r, idx_r, sc_r], [kv_r, idx_r, sc_r], wp["scratch"],
                  lead=tuple(runs_s))
        # 3. indexer q rows: this rank's index head, rotated (bf16), widened, zero padding rows
        qrows_v[pl.ds(0, t), :] = rotate_stage.rotate_rows(iq_v[...], hmat).astype(F32)
        qrows_v[pl.ds(t, plan.q_pad), :] = jnp.zeros((plan.q_pad, d), F32)

        # 4. + 5. indexer (resident scores, scoped) and the score-row gather
        def idx_region(out_v, *scr):
            indexer_loop.block_scores_loop_body(work_s, tinfo_s, spages_s, nwork_s, qrows_v, idx_r, itab, out_v,
                                                *scr, block_q=plan.block_q, **v3)

            def row(i, carry):
                scores_v[pl.ds(i, 1), :] = out_v[pl.ds(col_s[i], 1), :]
                return carry
            lax.fori_loop(0, t, row, 0)
        pl.run_scoped(idx_region, idx_out, *idx_scratch)
        if oproj_at == "idx":
            for c in pf:
                c.start()
        # 6. slot candidates (rank of DCP 2)
        w_cpos.wait()
        stage.run(cp["kern"], [cpos_v, scores_v], [cand_v], cp["scratch"], lead=(rank_s,))
        # 7. q rotation
        for i in range(hl):
            qrot_v[i] = rotate_stage.rotate_rows(q_v[i], hmat)
        # 8. fused DCP attention over the merged candidates
        for c in (w_lp, w_ll, w_base, w_had):
            c.wait()
        with barrier(msa_dcp_fused, bar.at[0]):
            stage.run(fp.kern, [qrot_v, cand_v, lp_v, ll_v, base_v, atab, kv_r, sc_r, had_v], [attn_v],
                      fp.scratch, lead=tuple(fsp), bufs=fbufs)
        # 9. o_proj
        if oproj_at == "late":
            for c in pf:
                c.start()
        for c in pf:
            c.wait()
        if in_kernel:
            xa_v[...] = oproj_stage.oproj_split(attn_v[...], ow_v[...], os_v[...], tab_v[...], scale=oscale)
            outs = [(xa_v, xa_out)]
        else:
            outs = [(attn_v, xa_out)]
        outs += list(zip((qrows_v, cand_v, attn_v), dbg_out))
        cps = [pltpu.make_async_copy(src, dst, osem.at[i]) for i, (src, dst) in enumerate(outs)]
        for c in cps:
            c.start()
        for c in cps:
            c.wait()

    staged_scratch = [pltpu.VMEM(tuple(x.shape), x.dtype) for x in staged] + [pltpu.SemaphoreType.DMA((n_staged,))]
    persist = [
        pltpu.VMEM((hl, t, d), BF16),                      # q
        *[pltpu.VMEM((t, d), BF16)] * 4,                   # k, v, iq, ik
        pltpu.VMEM((t + plan.q_pad, d), F32),              # indexer q rows
        pltpu.VMEM((t, plan.width), F32),                  # gathered scores
        pltpu.VMEM((t, 2 * topk), F32),                    # candidates (the fused call's cand)
        pltpu.VMEM((hl, t, d), BF16),                      # rotated q
        pltpu.VMEM((t, hl * d), BF16),                     # attention out
        *([pltpu.VMEM((t, g.h), BF16), pltpu.VMEM(tuple(o_w.shape), o_w.dtype), pltpu.VMEM((1, g.h), F32),
           pltpu.VMEM(tuple(s_table.shape), s_table.dtype)] if in_kernel else
          [pltpu.VMEM((8, 128), BF16), pltpu.VMEM((8, 128), o_w.dtype), pltpu.VMEM((8, 128), F32),
           pltpu.VMEM((8, 128), F32)]),
        pltpu.SemaphoreType.DMA((3,)),
        pltpu.SemaphoreType.REGULAR((1,)),                 # fused barrier round
        pltpu.SemaphoreType.DMA((1 + (len(DEBUG_OUTPUTS) if debug else 0),)),
    ]
    scratch = staged_scratch + persist + list(fused_bufs)
    persist_bytes = _bytes(staged) + _bytes(persist)
    idx_bytes = idx_scr_bytes + plan.max_tiles * plan.block_q * plan.width * 4
    vmem = persist_bytes + max(idx_bytes, fp.vmem_limit, cp["vmem_bytes"]) + (8 << 20)

    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    t_out = [jax.ShapeDtypeStruct((t, g.h) if in_kernel else (t, hl * d), BF16)]
    if alias:
        t_out += [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (kv, idx, sc)]
    if debug:
        t_out += [jax.ShapeDtypeStruct((t + plan.q_pad, d), F32), jax.ShapeDtypeStruct((t, 2 * topk), F32),
                  jax.ShapeDtypeStruct((t, hl * d), BF16)]
    call = pl.pallas_call(
        parent,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=n_sp, grid=(1,), in_specs=[anyspec] * len(any_ops),
            out_specs=[anyspec] * len(t_out), scratch_shapes=scratch),
        out_shape=t_out,
        input_output_aliases={cache_at + i: 1 + i for i in range(3)} if alias else {},
        compiler_params=pltpu.CompilerParams(collective_id=None, vmem_limit_bytes=min(vmem, 60 << 20),
                                             disable_bounds_checks=True),
        interpret=True if interpret else False,
        name=f"mkb_c32_nsx-t{t}",
    )
    res = call(*smem_ops, *any_ops)
    xa, rest = res[0], list(res[1:])
    if not in_kernel:
        xa = oproj_stage.served_oproj_at(xa, o_w, o_s, form=oform, interpret=interpret)
    caches = rest[:3] if alias else [kv, idx, sc]
    dbg = rest[3:] if alias else rest
    return (xa, *caches, *dbg)


# ---- the indexer's large class: in-op fallback to the served non-split composition (mkb_backbone c32ns) ----------

def c32_ns_fallback_layer(plan, meta, qkv, cos_sin, qk_tab, kv, idx, sc, o_w, o_s, me, *, row0, geom, decode_rows=8,
                          interpret=False, alias_caches=None, debug=False):
    """The served c32 non-split composition (mkb.c32_attn.served_c32_nosplit: msa_write_and_candidates_dcp ->
    rotate_queries -> fused call over the merged [T, 2K] candidates -> served o_proj) with the write as
    c32_layer.c32_write_call (write-through, HBM-pinned caches) and the candidates as msa_dcp.candidates_dcp (the
    served call's second half, its own lax.cond on the large class). The fused call is c32_layer.c32_fused_call
    (the served fused body in a parent call: the served route at every T of the c32ns window, checked at arm time).
    meta: (seq_lens, block_tables, cu_q_lens, distribution). Returns (xa bf16 [T, H], kv, idx, sc[, attn])."""
    from vllm_torchtpu.kernels.experimental.mkb import c32_layer

    g = geom
    t, d, hl = g.t, g.d, g.nq_heads
    sl, bt, cu, dist = meta
    q, k, v, iq, ik = qnr.qk_norm_rope(qkv, cos_sin, qk_tab, num_heads=hl, num_kv_heads=1, head_dim=d, eps=g.eps,
                                       q_head_major=True, interpret=interpret)
    alias = interpret if alias_caches is None else alias_caches
    iq, kv, idx, sc = c32_layer.c32_write_call(plan, k, v, ik, iq, kv, idx, sc, row0=row0, interpret=interpret,
                                               alias_caches=alias)
    # every later cache reader after the write (write-through: XLA does not see it), reading the caches in HBM
    iq, kv, idx, sc = lax.optimization_barrier((iq, kv, idx, sc))
    kv, idx, sc = hbm_caches((kv, idx, sc), alias)
    cand = msa_dcp.candidates_dcp(
        iq[:, None], idx, sl, bt, cu, dist, block_size=msa.page_size(kv), topk=g.topk, init_blocks=0,
        local_blocks=1, rank=plan.rank.reshape(-1)[0], dcp=g.dcp, scale_cache=msa_fp4.with_row0(sc, row0),
        interpret=interpret, decode_rows=decode_rows)  # [T, 2K]
    qr = msa_fp4.rotate_queries(q)
    att = c32_layer.c32_fused_call(plan, meta, qr, cand, kv, sc, me, row0=row0, geom=g, interpret=interpret)
    xa = oproj_stage.served_oproj_at(att, o_w, o_s.reshape(-1), interpret=interpret)
    return (xa, kv, idx, sc, att) if debug else (xa, kv, idx, sc)


def c32_ns_or_fallback(plan, meta, qkv, cos_sin, qk_tab, kv, idx, sc, o_w, o_s, s_table, me, *, row0, geom,
                       decode_rows=8, interpret=False, alias_caches=None, debug=False, static_small=False):
    """lax.cond(plan.small_ok, c32_ns_layer, c32_ns_fallback_layer) (c32_layer.c32_split_or_fallback's pattern):
    small_ok (not any(is_large) of the served non-split class plan) derives from cu_q_lens / distribution only, the
    same on every rank, so the branches' collectives pair up. meta: (seq_lens, block_tables, cu_q_lens,
    distribution). Returns (xa, kv, idx, sc) (debug, interpreter only: + the attention output bf16 [T, Hl D])."""
    alias = interpret if alias_caches is None else alias_caches
    assert alias or not debug
    o_s2 = o_s.reshape(1, -1).astype(F32)

    def mkb(ops):
        q_, kv_, idx_, sc_ = ops
        xa, *rest = c32_ns_layer(plan, meta[:3], q_, cos_sin, qk_tab, kv_, idx_, sc_, o_w, o_s2, s_table, me,
                                 row0=row0, geom=geom, interpret=interpret, alias_caches=alias, debug=debug)
        if debug:
            return (xa, *rest[:3], rest[3 + DEBUG_OUTPUTS.index("attn")])
        return (xa, *rest) if alias else xa

    def fallback(ops):
        q_, kv_, idx_, sc_ = ops
        xa, *rest = c32_ns_fallback_layer(plan, meta, q_, cos_sin, qk_tab, kv_, idx_, sc_, o_w, o_s, me, row0=row0,
                                          geom=geom, decode_rows=decode_rows, interpret=interpret,
                                          alias_caches=alias, debug=debug)
        return (xa, *rest) if alias else xa

    # A request needs more than LARGE_CLASS_ROWS folded index rows for the large class: a step of T rows folded
    # 1 times that cannot hold one takes the MKB branch statically (T is concrete per bucket here). The
    # in-op cond costs up to ~19 us/layer (mb16) where it remains.
    # static_small: the runner routes every step holding a large-class request off the MKB buckets
    # (TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE).
    if static_small or qkv.shape[0] * (1) <= LARGE_CLASS_ROWS:
        res = mkb((qkv, kv, idx, sc))
        return tuple(res) if alias else (res, kv, idx, sc)
    small_ok = jnp.asarray(plan.small_ok).reshape(-1)[0]
    res = lax.cond(small_ok, mkb, fallback, (qkv, kv, idx, sc))
    return tuple(res) if alias else (res, kv, idx, sc)
