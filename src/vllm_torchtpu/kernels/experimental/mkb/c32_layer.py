# SPDX-License-Identifier: Apache-2.0
"""MKB c32 split attention layer (bitwise MKB, "MKB-B"): one c32 served decode attention layer + o_proj as one
gridless parent pallas_call (grid=(1,)) per layer, per rank of the 8-rank TP mesh (DCP 2, 4 lanes).

Served composition replaced (mkb.c32_attn.served_attention_c32 + o_proj; ops/msa.py split branch):
  qk_norm_rope -> group gather of index q over the lane's 4 ranks -> fp4 write -> split_candidates (rotate + fold
  index q, small-class block scores, score-row gather, slot candidates) -> group all-to-all of the parts ->
  rotate q -> fused DCP attention (OPT pair+rows+mt+rls+one+pv1+g32+ip+pes: lanes' lists merged in the body; unpaired
  below FUSED_PAIR_MIN_TOKENS) -> o_proj.

Stages in the parent (each the served kernel body through stage.run, except the rotations / fold / o_proj, which
are the c16 MKB in-kernel forms; see c32_split_layer for what overlaps what):
  1 rope                 qk_norm_rope._kernel (rotate_q=False)
  2 gather.start         tp_all_reduce.group_parts(gather) start: barrier + 3 remote copies of iq [T, D] bf16
  3 write                msa_write.write_fp4_runs(parts) body (`_fp4_kernel_smem`), write-through caches
  4 gather.finish
  5 q rows               per lane slab: rotate_stage.rotate_rows (bf16 rounded), then the served K25 fold as a
                         one-hot matmul by the prologue's fold_src (exact), f32, zero pad rows
  6 indexer              indexer_loop.block_scores_loop_body (served _kernel_v3 per work item), resident scores;
                         its prologue split before 4 (table runs, then the first page groups under the gather finish)
  7 row gather           scores[i] = out[col_rows[i]] for the H * T folded rows
  8 candidates           msa_dcp.decode_candidates_parts body (vrank of vdcp 8)
  9 a2a.start            group_parts(all-to-all) start of the [4, T, 32] parts
 10 rotate q             rotate_rows per query head (under the all-to-all)
 11 a2a.finish
 12 fused                msa_dcp_fused.fused_attend_and_merge(parts) body, cand [4, T, 32] merged in the body
 13 o_proj               oproj_stage.oproj_split (weights prefetched from after the indexer), with the served row
                         scale of the bucket's served form (oproj_stage.served_oproj_form, the env at trace time:
                         FP8_SPLIT_BF16 -> exact pow2, else the XLA exp2 table); above TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS
                         the served o_proj is x @ bf16(w) * w_scale ("widen"): the parent then returns the attention
                         output and the o_proj runs after the call as that XLA op (oproj_stage.served_oproj_at)
Each stage with a barrier round has its own REGULAR semaphore (gather, all-to-all, fused; layer.barrier), so the
call has no collective id. Caches: write-through (plain ANY inputs written in kernel, no input_output_aliases next
to remote DMA); `alias_caches` (the CPU interpreter, whose input refs do not carry writes out) aliases them instead.
Write-through caches are pinned to HBM (`hbm_caches`): XLA sees a read-only operand, and its memory-space assignment
may prefetch a small one into VMEM (copy-start / copy-done before the call), so the kernel's writes land in that
temporary copy and never reach the cache (the scale pages at T16 / T32, 2 / 4 MiB per rank, j-ba91450c).
"""

import dataclasses
import os
import functools
from math import prod

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.collectives import tp_all_reduce as tar
from vllm_torchtpu.kernels.experimental.mkb import attn_stage, indexer_loop, oproj_stage, rotate_stage, stage
from vllm_torchtpu.kernels.experimental.mkb.layer import barrier, write_rows
from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_dcp, msa_dcp_fused, msa_fp4, msa_write
from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as qnr
from vllm_torchtpu.models.minimax_m3.kernels.msa_write import _hadamard

F32, BF16, I32, E4M3 = jnp.float32, jnp.bfloat16, jnp.int32, jnp.float8_e4m3fn

# debug=True extra outputs (bitwise localization): indexer q rows f32 [H T + q_pad, D], the exchanged candidate
# parts f32 [lanes, T, 2 topk], the fused attention output bf16 [T, Hl D].
DEBUG_OUTPUTS = ("qrows", "cand", "attn")
# Timing probe (microbench only): TPU_MINIMAX_M3_MK_C32_PROBE, "+"-joined: "nogather" / "noa2a" replace the index q
# group gather / the parts all-to-all by local copies (wrong numerics), to size what each exchange costs in the parent;
# "noa2abar" keeps the all-to-all copies without their own barrier round (same bits expected).
_PROBE = set(os.environ.get("TPU_MINIMAX_M3_MK_C32_PROBE", "").split("+"))
# TPU_MINIMAX_M3_MK_C32_SCOPES=1 (profiling only): each stage of the split layer's parent body in its own named
# scope, a Mosaic trace region under LIBTPU_INIT_ARGS=--xla_enable_custom_call_region_trace (same code otherwise).
_SCOPES = os.environ.get("TPU_MINIMAX_M3_MK_C32_SCOPES", "") == "1"


@dataclasses.dataclass(frozen=True)
class C32Geom:
    t: int                 # decode rows (T)
    h: int = 6144          # hidden
    nq_heads: int = 8      # per-rank query heads
    d: int = 128
    rotary: int = 64
    nq: int = 1536         # qkv width per rank (q 1024 + k, v, iq, ik)
    eps: float = 1e-6
    n: int = 8             # TP ranks
    dcp: int = 2           # DCP ranks; lanes = n // dcp
    topk: int = 16
    oproj_at: str = "idx"  # o_proj weight DMA start: entry | idx (after the indexer) | late (at o_proj)

    @property
    def lanes(self):
        return self.n // self.dcp


# VMEM limit headroom over the declared scratch (Mosaic's internal scratch).
VMEM_MARGIN = 6 << 20
# The fused stage pairs its 8-row tiles ("pair") from this many rows (every step below it runs unpaired). The paired
# bodies are ~7k of the call's 26-33k bundles, code the program loads at every call (xprof overlay-wait at the call's
# start, ~0.37 ns per bundle in the 60-layer program): ~2.6 us per call, more than pairing saves in the fused stage
# (bench: 0 at T16, +0.5..2.9 us at T96).
FUSED_PAIR_MIN_TOKENS = 128

# The slot candidates loop over their whole 128-row blocks (msa_dcp loop_blocks; the row count a multiple of
# msa_dcp._SLOT_ROWS) from this many folded rows (T64 at 4 lanes) instead of pairing unrolled blocks: the same
# picks, less code.
CANDIDATES_LOOP_MIN_ROWS = 256

# Rows of the score-row gather (stage 7) per loop step: each row is a dependent SMEM read -> address -> load -> store
# chain, so one row per step leaves the chain exposed on every row.
ROW_GATHER_UNROLL = 8

# The o_proj's column chunks, run in a loop (oproj_stage.oproj_split_cols): unrolled over all 6144 columns its dot
# was ~2.2k of the call's ~22k bundles, code the program loads at every call.
OPROJ_CHUNKS = 4

# The small class takes requests of at most this many folded index rows (msa_indexer class plan, decode tiles).
LARGE_CLASS_ROWS = 128

def _bytes(shapes):
    """Bytes of the array-typed entries of a scratch / operand list (semaphores skipped)."""
    total = 0
    for s in shapes:
        try:
            total += prod(s.shape) * jnp.dtype(s.dtype).itemsize
        except (AttributeError, TypeError):
            continue
    return total


def hbm_caches(caches, alias):
    """The write-through caches as pallas_call operands: constrained to HBM (identity on values) unless aliased.
    An unaliased operand is read-only to XLA, which may place it in VMEM (memory-space assignment prefetch) and
    hand the kernel that copy: the in-kernel writes are then lost. Not a kill-switched pin (hbm_pin.pin_hbm):
    without it the result is wrong, not slower."""
    if alias:
        return list(caches)
    return [pltpu.with_memory_space_constraint(c, pltpu.HBM) for c in caches]


def write_parts(kv, idx, sc, row0, tw, d, max_runs):
    """msa_write.write_fp4_runs(parts) of a tw-row write (tw = layer.write_rows(T): T8 / T24 write 16 rows, the
    padding rows have page -1 in the prologue's run tables, so no run selects them)."""
    zt = jnp.zeros((tw,), I32)
    k0 = jnp.zeros((tw, 1, d), BF16)
    return msa_write.write_fp4_runs(kv, idx, sc, row0, k0, k0, k0[:, 0], zt, zt, max_runs=max_runs, parts=True)


def pad_write_rows(src, pad, t):
    """The write stage's k / v / ik refs: `src` as is (T % 16 == 0, pad None), else the [tw, D] `pad` buffers with
    rows [0, T) = src and zero padding rows (layer.layers_call's staging; padding rows are never selected)."""
    if pad is None:
        return list(src)
    for s_, p_ in zip(src, pad):
        p_[...] = jnp.zeros(p_.shape, p_.dtype)
        p_[pl.ds(0, t), :] = s_[...]
    return list(pad)


def c32_split_layer(plan, meta, qkv, cos_sin, qk_tab, kv, idx, sc, o_w, o_s, s_table, me, *, row0, geom,
                    interpret=False, alias_caches=None, debug=False, tail=None, kv_layer=None, sc_share=4):
    """One c32 attention layer + o_proj per rank: (plan: c32_prologue.C32Plan, meta: (seq_lens, block_tables,
    cu_q_lens) for the stage parts' statics, qkv [T, nq] bf16, cos_sin [T, 64] bf16, qk_tab [11, D] f32, the
    layer's kv / index / scale caches, o_w e4m3 [Hl D, H], o_s f32 [1, H], s_table f32 [1, 768]
    (oproj_stage.scale_table), me i32[1] this TP rank; row0: the layer's static scale row) ->
    (xa bf16 [T, H], kv, idx, sc[, *DEBUG_OUTPUTS]). With write-through caches (alias_caches False, the TPU
    default) the returned caches are the inputs, written in place: tie later readers to xa
    (optimization_barrier).
    kv_layer (TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK): i32[1], kv / idx / sc are the layer-major stacks ([L, ...], the
    scale stack one row per sc_share layers); the body reads row kv_layer (scale row kv_layer // sc_share) in place.
    tail (c32 Tier B, mkb.c32_ep_layer.EpTail): a stage after the in-kernel o_proj (the EP MoE block); the call then
    returns (*tail.out_shapes, kv, idx, sc) instead of xa: tail.operands are extra ANY inputs, tail.scratch extra
    persistent scratch, tail.start(ins, scr) runs at entry (weight prefetch under attention), tail.run(xa_v, ins,
    outs, scr, st, spare) after the o_proj
    (spare: the o_proj weight's VMEM buffer, e4m3 [Hl D, H], free for the tail to reuse)."""
    g = geom
    t, d, hl, lanes = g.t, g.d, g.nq_heads, g.lanes
    nrows = lanes * t  # folded index rows
    assert plan.num_tokens == t and plan.num_heads == lanes, (plan.num_tokens, plan.num_heads, t, lanes)
    alias = interpret if alias_caches is None else alias_caches
    sl, bt, cu = meta
    stacked = kv_layer is not None
    kv_st, idx_st, sc_st = kv, idx, sc  # the call's cache operands (the stacks when stacked)
    if stacked:  # the stage parts are built from one layer's abstract value (row 0; unused as operands)
        kv, idx, sc = kv[0], idx[0], sc[0]
    page = msa.page_size(kv)
    topk = g.topk

    # ---- stage parts (static bodies; their XLA operands are the prologue's) ----
    tw = write_rows(t)  # the fp4 write's rows: T8 / T24 write a 16-row-padded batch (the prologue's padded runs)
    wp = write_parts(kv, idx, sc, row0, tw, d, plan.max_runs)
    axis = attn_stage.dcp_partner("x")
    fp = msa_dcp_fused.fused_attend_and_merge(
        plan.fsp[0], jnp.zeros((hl, t, d), BF16), kv, jnp.zeros((lanes, t, 2 * topk), F32), sl, bt, cu,
        msa_fp4.with_row0(sc, row0), plan.hadamard, axis=axis, dcp=g.dcp, sm_scale=d ** -0.5, topk=topk,
        interpret=interpret, parts=True, no_pair=t < FUSED_PAIR_MIN_TOKENS, lean_select=True)
    assert fp.num_sp == 3 and len(fp.operands) == 12, (fp.num_sp, len(fp.operands))
    # From T64 (CANDIDATES_LOOP_MIN_ROWS folded rows) the 128-row blocks run in a loop: their unrolled pair bodies
    # were 4.2k of the call's 26.4k bundles at T96, code the program loads at every call.
    cp = msa_dcp.decode_candidates_parts(nrows, plan.width, block_size=page, topk=topk, init_blocks=0,
                                         local_blocks=1, dcp=g.dcp * lanes,
                                         depth=envs.TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS,
                                         loop_blocks=nrows >= CANDIDATES_LOOP_MIN_ROWS
                                         and nrows % msa_dcp._SLOT_ROWS == 0,
                                         sentinel=True, scores_in_vmem=nrows % msa_dcp._SLOT_ROWS == 0)
    assert cp["pos_lanes"] == plan.cand_pos.shape[1], (cp["pos_lanes"], plan.cand_pos.shape)
    idx_scratch, idx_scr_bytes = indexer_loop.scratch_shapes(
        idx.shape, idx.dtype, plan.itable.shape, plan.itable.dtype, block_q=plan.block_q,
        pages_per_step=plan.pages_per_step, slots=plan.slots)
    idx_out = pltpu.VMEM((plan.max_tiles * plan.block_q, plan.width), F32)
    gpart = tar.group_parts(g.n, g.dcp, True, interpret)
    apart = tar.group_parts(g.n, g.dcp, False, interpret)
    rope = functools.partial(qnr._kernel, num_heads=hl, num_kv_heads=1, head_dim=d, rotary_dim=g.rotary, eps=g.eps,
                             q_head_major=True, rotate_q=False)
    # The CPU interpreter loses the grid context inside run_scoped, and the fused body reads pl.program_id: its
    # scratch is the parent's there (stage.run bufs).
    # TPU_MINIMAX_M3_MK_C32_ENTRY_BARRIER: one barrier round at the call's entry over the lane group and the DCP
    # partner covers every exchanging stage; the fused stage's scratch (its partner's copies land there) then lives
    # for the whole call instead of a scoped region whose memory an earlier stage's scoped scratch shares.
    entry = bool(envs.TPU_MINIMAX_M3_MK_C32_ENTRY_BARRIER) and not interpret
    fused_bufs = stage.shapes([], [], fp.scratch) if interpret or entry else []
    # The first page groups' copies (prologue part b) in a loop: unrolled, they were ~1.0k of the call's bundles,
    # code reloaded at every call, for copies issued under the index q gather's wait (stage 4).
    v3 = dict(plan.v3_kwargs(), loop_prologue=True)
    oproj_at = g.oproj_at
    assert oproj_at in ("entry", "idx", "late"), oproj_at
    # the served o_proj form of this bucket: in the parent (a split form, its served row scale) or after it
    oform = oproj_stage.served_oproj_form(t, hl * d, g.h)
    oscale = oproj_stage.kernel_scale(oform)
    in_kernel = oscale is not None
    assert tail is None or (in_kernel and not debug), "tail: in-kernel o_proj buckets only, no debug outputs"
    t_ops = list(tail.operands) if tail is not None else []
    t_scr = list(tail.scratch) if tail is not None else []
    t_outs = list(tail.out_shapes) if tail is not None else []

    me_op = me.reshape(1).astype(I32)
    if stacked:  # the layer row rides in `me` (scalar-prefetched in every form): me_s[1]
        me_op = jnp.concatenate([me_op, kv_layer.reshape(1).astype(I32)])
    smem_ops = [me_op, plan.vrank, *plan.runs, plan.work, plan.tile_info, plan.seq_pages,
                plan.nwork, plan.col_rows, *plan.fsp]
    # TPU_MINIMAX_M3_MK_C32_ASYNC_SMEM: only `me` is scalar-prefetched; the other step tables go in as HBM refs
    # copied to SMEM scratch all at once at the body's entry and waited right before their first reader (the
    # prefetch copies them one after another before the body: ~13 us at every T, served scopes j-39fe3760).
    asm = bool(getattr(envs, "TPU_MINIMAX_M3_MK_C32_ASYNC_SMEM", False))
    late_ops = smem_ops[1:] if asm else []
    smem_ops = smem_ops[:1] if asm else smem_ops
    late_scratch = ([pltpu.SMEM(tuple(x.shape), x.dtype) for x in late_ops]
                    + [pltpu.SemaphoreType.DMA((len(late_ops),))]) if asm else []
    partner, factors = (jnp.asarray(m, BF16) for m in qnr._rope_matrices(d, g.rotary))
    staged = [qkv, cos_sin, partner, factors, qk_tab.astype(F32), plan.fold_src, plan.cand_pos, plan.local_page,
              plan.local_limit, plan.base, plan.hadamard]
    any_ops = [*late_ops, *staged, plan.itable, plan.atable, *hbm_caches((kv_st, idx_st, sc_st), alias), o_w,
               o_s.reshape(1, -1).astype(F32), s_table, *t_ops]
    n_sp, n_staged = len(smem_ops), len(staged)
    cache_at = n_sp + len(late_ops) + n_staged + 2  # kv, idx, sc operand indices (scalar prefetch included)

    def parent(*refs):
        sc = msa_dcp_fused._Scopes(_SCOPES and not interpret)
        sc.enter("mk_s00_entry")  # the body's first instruction: what precedes it is the call's own prologue
        it = iter(refs)
        take = lambda k: [next(it) for _ in range(k)]  # noqa: E731
        if asm:
            (me_s,) = take(1)
            late_h = take(len(late_ops))
        else:
            me_s, vrank_s = take(2)
            runs_s = take(5)
            work_s, tinfo_s, spages_s, nwork_s, col_s = take(5)
            fsp = take(3)
        staged_h = take(n_staged)
        itab, atab, kv_in, idx_in, sc_in, ow_h, os_h, tab_h = take(8)
        tail_in = take(len(t_ops))
        if tail is None:
            (xa_out,) = take(1)
        else:
            tail_out = take(len(t_outs))
        kv_r, idx_r, sc_r = take(3) if alias else (kv_in, idx_in, sc_in)
        if stacked:
            lay = me_s[1]
            kv_r, idx_r, sc_r = kv_r.at[lay], idx_r.at[lay], sc_r.at[lay // sc_share]
        dbg_out = take(len(DEBUG_OUTPUTS)) if debug else []
        # persistent scratch
        (qkv_v, cs_v, pa_v, fa_v, qt_v, src_v, cpos_v, lp_v, ll_v, base_v, had_v, ssem) = take(n_staged + 1)
        (q_v, k_v, v_v, iq_v, ik_v, gat_v, qrows_v, scores_v, cand_v, a2a_in, a2a_out, qrot_v, attn_v, xa_v,
         ow_v, os_v, tab_v, psem, gsend, grecv, asend, arecv, bar, osem) = take(24)
        wpad = take(3) if tw != t else None
        fbufs = take(len(fused_bufs)) if interpret or entry else None
        tail_scr = take(len(t_scr))
        late_w = {}
        if asm:
            late_v = take(len(late_ops))
            (lsem,) = take(1)
            lc = [pltpu.make_async_copy(h, v, lsem.at[i]) for i, (h, v) in enumerate(zip(late_h, late_v))]
            vrank_s, *rest_v = late_v
            runs_s, (work_s, tinfo_s, spages_s, nwork_s, col_s), fsp = rest_v[:5], rest_v[5:10], rest_v[10:13]
            late_w = dict(vrank=lc[:1], runs=lc[1:6], idx=lc[6:10], col=lc[10:11], fsp=lc[11:14])
        tail_st = tail.start(tail_in, tail_scr) if tail is not None else None

        def need(group):
            for c in late_w.pop(group, ()):
                c.wait()
        if entry:
            # 0. entry barrier round: the 4 lane-group ranks (gather, all-to-all) and the DCP partner (fused). Its own
            # REGULAR semaphore; waited at stage 2, so its latency runs under the operand copies and the rope.
            me0 = me_s[0]
            a0, b0 = me0 // g.dcp, lax.rem(me0, g.dcp)
            peers = [(b0 + j * g.dcp,) for j in range(lanes)]
            peers += [(a0 * g.dcp + lax.rem(b0 + k, g.dcp),) for k in range(1, g.dcp)]
            for dev in peers:
                pl.semaphore_signal(bar.at[0], inc=1, device_id=dev, device_id_type=pl.DeviceIdType.MESH)

        sc.enter("mk_s00_copies")
        if asm:
            for c in lc:
                c.start()
        # Small operands: all in flight at entry, each waited right before its first reader (stage.ToVmem would
        # copy them one by one at their stages' entries, on the critical path).
        st = [pltpu.make_async_copy(src, dst, ssem.at[i]) for i, (src, dst) in enumerate(zip(
            staged_h, (qkv_v, cs_v, pa_v, fa_v, qt_v, src_v, cpos_v, lp_v, ll_v, base_v, had_v)))]
        for c in st:
            c.start()
        (w_qkv, w_cs, w_pa, w_fa, w_qt, w_src, w_cpos, w_lp, w_ll, w_base, w_had) = st
        pf = [pltpu.make_async_copy(src, dst, psem.at[i]) for i, (src, dst) in
              enumerate(((ow_h, ow_v), (os_h, os_v), (tab_h, tab_v)))] if in_kernel else []
        if oproj_at == "entry":
            for c in pf:
                c.start()
        axis.me_ref = me_s
        hmat = _hadamard(d)

        # 1. qk_norm_rope
        sc.enter("mk_s01_rope")
        for c in (w_qkv, w_cs, w_pa, w_fa, w_qt):
            c.wait()
        stage.run(rope, [qkv_v, cs_v, qt_v, pa_v, fa_v], [q_v, k_v, v_v, iq_v, ik_v], ())
        # 2. index q gather over the lane's group (copies in flight under the write)
        sc.enter("mk_s02_gather_start")
        if "nogather" in _PROBE:  # timing probe only: every lane slab = this rank's iq (wrong numerics)
            for a in range(lanes):
                gat_v[a] = iq_v[...]
        elif entry:
            pl.semaphore_wait(bar.at[0], lanes + g.dcp - 1)
            tar.BARRIER_SKIP[0] = True
            try:
                gsends = gpart.start(me_s, iq_v, gat_v, gsend, grecv)
            finally:
                tar.BARRIER_SKIP[0] = False
        else:
            with barrier(tar, bar.at[0]):
                gsends = gpart.start(me_s, iq_v, gat_v, gsend, grecv)
        # 3. fp4 KV / index write (write-through: the indexer and the fused stage read these refs after it)
        sc.enter("mk_s03_write")
        need("runs")
        stage.run(wp["kern"], [*pad_write_rows((k_v, v_v, ik_v), wpad, t), kv_r, idx_r, sc_r], [kv_r, idx_r, sc_r],
                  wp["scratch"], lead=tuple(runs_s))
        idx_ops = (work_s, tinfo_s, spages_s, nwork_s, qrows_v, idx_r, itab)

        def gather_qrows(idx_bufs):
            # 4. the indexer's first page groups (they read the index cache: after the write), issued while the index q
            # gather is still in flight (in the 60-layer program the gather finish waits ~3 us after the write)
            sc.enter("mk_s04_gather_finish")
            indexer_loop.block_scores_prologue("b", *idx_ops, *idx_bufs, block_q=plan.block_q, **v3)
            if "nogather" not in _PROBE:
                gpart.finish(me_s, gat_v, grecv, gsends)
            # 5. indexer q rows: lane slab a = index head a; rotate (bf16, as msa_fp4.rotate_queries), fold by the
            # served K25 one-hot (one product per row: exact), f32, zero padding rows.
            sc.enter("mk_s05_qrows")
            rot = jnp.concatenate([rotate_stage.rotate_rows(gat_v[a], hmat) for a in range(lanes)], axis=0)
            w_src.wait()
            onehot = (src_v[...] == lax.broadcasted_iota(I32, (nrows, nrows), 1)).astype(BF16)
            qrows_v[pl.ds(0, nrows), :] = jnp.dot(onehot, rot, preferred_element_type=F32)
            qrows_v[pl.ds(nrows, plan.q_pad), :] = jnp.zeros((plan.q_pad, d), F32)

        # 6. + 7. indexer (resident scores, scoped) and the folded rows' score-row gather. Steps 4 and 5 run inside its
        # scope, after both halves of its prologue: the table-run copies, then the first page groups, both issued
        # before the gather finish.
        def idx_region(out_v, *scr):
            sc.enter("mk_s03b_idx_runs")
            indexer_loop.block_scores_prologue("a", *idx_ops, out_v, *scr, block_q=plan.block_q, **v3)
            gather_qrows((out_v, *scr))
            sc.enter("mk_s06_indexer")
            indexer_loop.block_scores_loop_body(*idx_ops, out_v, *scr, block_q=plan.block_q, prologue=False, **v3)

            def row(i, carry):
                scores_v[pl.ds(i, 1), :] = out_v[pl.ds(col_s[i], 1), :]
                return carry
            lax.fori_loop(0, nrows, row, 0, unroll=ROW_GATHER_UNROLL)
            sc.close()  # the scopes opened in the region close in it
        sc.close()
        need("idx")
        need("col")
        pl.run_scoped(idx_region, idx_out, *idx_scratch)
        if oproj_at == "idx":
            for c in pf:
                c.start()
        # 8. slot candidates of every folded row
        sc.enter("mk_s08_candidates")
        need("vrank")
        w_cpos.wait()
        stage.run(cp["kern"], [cpos_v, scores_v], [cand_v], cp["scratch"], lead=(vrank_s,))
        # 9. parts all-to-all: block a (index head a) to lane a
        sc.enter("mk_s09_a2a_start")
        for a in range(lanes):
            a2a_in[a] = cand_v[pl.ds(a * t, t), :]
        if "noa2a" in _PROBE:  # timing probe only: keep this rank's own parts (wrong numerics)
            a2a_out[...] = a2a_in[...]
        elif "noa2abar" in _PROBE or entry:
            # The gather's barrier round (stage 2, same group, same call) already has every peer in this call, and
            # a2a_out is call-lifetime scratch: the copies need no round of their own. Probe until proven bitwise.
            tar.BARRIER_SKIP[0] = True
            try:
                asends = apart.start(me_s, a2a_in, a2a_out, asend, arecv)
            finally:
                tar.BARRIER_SKIP[0] = False
        else:
            with barrier(tar, bar.at[1]):
                asends = apart.start(me_s, a2a_in, a2a_out, asend, arecv)
        # 10. q rotation under the exchange
        sc.enter("mk_s10_qrot")
        for i in range(hl):
            qrot_v[i] = rotate_stage.rotate_rows(q_v[i], hmat)
        # 11.
        sc.enter("mk_s11_a2a_finish")
        if "noa2a" not in _PROBE:
            apart.finish(me_s, a2a_out, arecv, asends)
        # 12. fused DCP attention (the lanes' lists merged in the body)
        sc.enter("mk_s12_fused")
        need("fsp")
        for c in (w_lp, w_ll, w_base, w_had):
            c.wait()
        msa_dcp_fused.BARRIER_SKIP[0] = entry
        try:
            with barrier(msa_dcp_fused, bar.at[2]):
                stage.run(fp.kern, [qrot_v, a2a_out, lp_v, ll_v, base_v, atab, kv_r, sc_r, had_v], [attn_v],
                          fp.scratch, lead=tuple(fsp), bufs=fbufs)
        finally:
            msa_dcp_fused.BARRIER_SKIP[0] = False
        # 13. o_proj
        sc.enter("mk_s13_oproj")
        if oproj_at == "late":
            for c in pf:
                c.start()
        for c in pf:
            c.wait()
        cps = []
        if in_kernel:
            def copy_out(cols):  # each o_proj column chunk goes out under the next chunk's dot
                return pltpu.make_async_copy(xa_v.at[:, cols], xa_out.at[:, cols], osem.at[0])

            oproj_stage.oproj_split_cols(attn_v[...], ow_v, os_v, tab_v[...], xa_v, scale=oscale,
                                         chunks=OPROJ_CHUNKS,
                                         on_chunk=None if tail is not None else lambda c: copy_out(c).start())
            if tail is not None:  # 14. the tail stage (EP MoE block) writes its own outputs
                sc.enter("mk_s14_tail")
                tail.run(xa_v, tail_in, tail_out, tail_scr, tail_st, spare=ow_v)  # o_w buffer: dead now
                sc.close()
                return
            cw = g.h // OPROJ_CHUNKS
            cps = [copy_out(pl.ds(j * cw, cw)) for j in range(OPROJ_CHUNKS)]  # waits only (osem.at[0])
            outs = []
        else:  # the o_proj runs after the call (served "widen"): the data output is the attention output
            outs = [(attn_v, xa_out)]
        sc.enter("mk_s15_out")
        outs += list(zip((qrows_v, a2a_out, attn_v), dbg_out))
        started = [pltpu.make_async_copy(src, dst, osem.at[i + 1]) for i, (src, dst) in enumerate(outs)]
        for c in started:
            c.start()
        for c in cps + started:
            c.wait()
        sc.close()

    staged_scratch = [pltpu.VMEM(tuple(x.shape), x.dtype) for x in staged] + [pltpu.SemaphoreType.DMA((n_staged,))]
    persist = [
        pltpu.VMEM((hl, t, d), BF16),                      # q
        *[pltpu.VMEM((t, d), BF16)] * 4,                   # k, v, iq, ik
        pltpu.VMEM((lanes, t, d), BF16),                   # gathered index q
        pltpu.VMEM((nrows + plan.q_pad, d), F32),          # indexer q rows
        pltpu.VMEM((nrows, plan.width), F32),              # gathered scores
        pltpu.VMEM((nrows, 2 * topk), F32),                # candidates
        pltpu.VMEM((lanes, t, 2 * topk), F32),             # all-to-all in
        pltpu.VMEM((lanes, t, 2 * topk), F32),             # all-to-all out (the fused call's cand)
        pltpu.VMEM((hl, t, d), BF16),                      # rotated q
        pltpu.VMEM((t, hl * d), BF16),                     # attention out
        # o_proj out, weight, scale, row-scale table (placeholders when the o_proj runs after the call)
        *([pltpu.VMEM((t, g.h), BF16), pltpu.VMEM(tuple(o_w.shape), o_w.dtype), pltpu.VMEM((1, g.h), F32),
           pltpu.VMEM(tuple(s_table.shape), s_table.dtype)] if in_kernel else
          [pltpu.VMEM((8, 128), BF16), pltpu.VMEM((8, 128), o_w.dtype), pltpu.VMEM((8, 128), F32),
           pltpu.VMEM((8, 128), F32)]),
        pltpu.SemaphoreType.DMA((3,)),
        *gpart.scratch, *apart.scratch,
        pltpu.SemaphoreType.REGULAR((3,)),                 # barrier rounds: gather, all-to-all, fused
        pltpu.SemaphoreType.DMA((2 + (len(DEBUG_OUTPUTS) if debug else 0),)),
        *([pltpu.VMEM((tw, d), BF16)] * 3 if tw != t else []),  # the write's 16-row-padded k, v, ik
    ]
    scratch = staged_scratch + persist + list(fused_bufs) + t_scr + late_scratch
    persist_bytes = _bytes(staged) + _bytes(persist) + _bytes(t_scr) + _bytes(fused_bufs)
    idx_bytes = idx_scr_bytes + prod(idx_out.shape) * 4
    # The largest stage scratch scoped inside the body. The fused stage's is its own scratch, scoped unless the parent
    # holds it (fused_bufs): fp.vmem_limit is its standalone call's limit, not a need, and a VMEM limit above the need
    # costs time on every call (kernels/tight_vmem.py).
    fused_scoped = 0 if fused_bufs else _bytes(stage.shapes([], [], fp.scratch))
    vmem = (persist_bytes + max(idx_bytes, fused_scoped, cp["vmem_bytes"], tail.vmem_scoped if tail else 0)
            + VMEM_MARGIN)

    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    t_out = [jax.ShapeDtypeStruct((t, g.h) if in_kernel else (t, hl * d), BF16)] if tail is None else list(t_outs)
    cache_out = len(t_out)  # the caches' output indices (alias): right after the data outputs
    if alias:
        t_out += [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (kv_st, idx_st, sc_st)]
    if debug:
        t_out += [jax.ShapeDtypeStruct((nrows + plan.q_pad, d), F32), jax.ShapeDtypeStruct((lanes, t, 2 * topk), F32),
                  jax.ShapeDtypeStruct((t, hl * d), BF16)]
    call = pl.pallas_call(
        parent,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=n_sp, grid=(1,), in_specs=[anyspec] * len(any_ops),
            out_specs=[anyspec] * len(t_out), scratch_shapes=scratch),
        out_shape=t_out,
        input_output_aliases={cache_at + i: cache_out + i for i in range(3)} if alias else {},
        # No stage uses the call's barrier semaphore (each has its own REGULAR one), so no collective id.
        compiler_params=pltpu.CompilerParams(collective_id=None, vmem_limit_bytes=min(vmem, (63 << 20) if tail is not None else (60 << 20)),
                                             disable_bounds_checks=True),
        interpret=True if interpret else False,
        name=f"mkb_c32_split-t{t}",
    )
    res = call(*smem_ops, *any_ops)
    if tail is not None:
        no = len(t_outs)
        caches = list(res[no:no + 3]) if alias else [kv_st, idx_st, sc_st]
        return (*res[:no], *caches)
    xa, rest = res[0], list(res[1:])
    if not in_kernel:  # served "widen" o_proj (x @ bf16(w) * w_scale) as the served XLA op
        xa = oproj_stage.served_oproj_at(xa, o_w, o_s, form=oform, interpret=interpret)
    caches = rest[:3] if alias else [kv_st, idx_st, sc_st]
    dbg = rest[3:] if alias else rest
    return (xa, *caches, *dbg)


# ---- the indexer's large class: in-op fallback to the served composition ---------------------------------------
# c32_split_layer scores the indexer's small class only (requests of <= 128 folded rows = 32 query rows at 4 index
# heads). A mixed decode step of T 48..224 can carry a request with more rows (a short prompt's prefill tail next
# to decodes); the served split path then takes msa_indexer.block_scores' large branch (its lax.cond on
# any(is_large); is_large depends on cu_q_lens and distribution[2] only, so it is the same on every rank). The
# served attention path itself is the same for such a step: every condition of ops/msa.py's split branch and of
# parts_to_fused (eligible / takes_parts / is_prefill_step / _packed_step) is static in T and S.
#
# c32_split_or_fallback branches in the op on the prologue's small_ok: the MKB layer, or the served composition:
#   rope (qk_norm_rope) -> write (c32_write_call: write_fp4_runs(parts) body, write-through, HBM-pinned caches)
#   -> group gather of index q -> msa_dcp.split_candidates (loop=False: its own large-class cond) -> group
#   all-to-all -> rotate_queries -> fused DCP attention (c32_fused_call: the fused body, OPT ...+ip, in a parent of
#   its own: the CPU interpreter cannot run the standalone fused call on the 8-rank mesh, and it is the MKB layer's
#   stage 12 as is) -> o_proj (oproj_stage.served_oproj_at: the bucket's served form, quant.apply's choice).
# The served msa_write_dcp cannot be used here: its input_output_aliases result would land in an XLA copy of a
# cache that is a plain (never returned) operand of this op, and the write would be lost.


def c32_write_call(plan, k, v, ik, iq, kv, idx, sc, *, row0, interpret=False, alias_caches=None):
    """The c32 fp4 KV / index / scale write alone (c32_split_layer's stage 3, msa_write.write_fp4_runs(parts)
    body on the prologue's run tables) as a parent call with write-through, HBM-pinned caches. k, v, ik, iq bf16
    [T, D]; iq passes through (a copy) as the call's data output. Returns (iq, kv, idx, sc): the caches are the
    inputs unless aliased (the CPU interpreter). With write-through caches XLA sees no write: take every later
    reader's cache operand from optimization_barrier((iq, kv, idx, sc)) with the returned iq used downstream (a
    token output nobody reads lets JAX / XLA drop the whole call), and keep those operands HBM-pinned (a VMEM
    prefetch of a cache parameter may be scheduled ahead of the write)."""
    t, d = k.shape
    tw = write_rows(t)
    alias = interpret if alias_caches is None else alias_caches
    wp = write_parts(kv, idx, sc, row0, tw, d, plan.max_runs)
    smem_ops = list(plan.runs)
    staged = [k, v, ik, iq]
    any_ops = [*staged, *hbm_caches((kv, idx, sc), alias)]
    n_sp = len(smem_ops)

    def parent(*refs):
        it = iter(refs)
        take = lambda n: [next(it) for _ in range(n)]  # noqa: E731
        runs_s = take(n_sp)
        k_h, v_h, ik_h, iq_h, kv_in, idx_in, sc_in = take(7)
        (iq_out,) = take(1)
        kv_r, idx_r, sc_r = take(3) if alias else (kv_in, idx_in, sc_in)
        k_v, v_v, ik_v, sem = take(4)
        wpad = take(3) if tw != t else None
        cps = [pltpu.make_async_copy(s, dd, sem.at[i]) for i, (s, dd) in enumerate(((k_h, k_v), (v_h, v_v),
                                                                                      (ik_h, ik_v), (iq_h, iq_out)))]
        for c in cps:
            c.start()
        for c in cps:
            c.wait()
        stage.run(wp["kern"], [*pad_write_rows((k_v, v_v, ik_v), wpad, t), kv_r, idx_r, sc_r], [kv_r, idx_r, sc_r],
                  wp["scratch"], lead=tuple(runs_s))

    scratch = ([pltpu.VMEM((t, d), BF16)] * 3 + [pltpu.SemaphoreType.DMA((4,))]
               + ([pltpu.VMEM((tw, d), BF16)] * 3 if tw != t else []))
    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    t_out = [jax.ShapeDtypeStruct((t, d), BF16)]
    o_specs = [anyspec]
    cache_out = len(t_out)  # the caches' output indices (alias): right after the data output
    if alias:
        t_out += [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (kv, idx, sc)]
        o_specs += [anyspec] * 3
    cache_at = n_sp + len(staged)
    call = pl.pallas_call(
        parent,
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=n_sp, grid=(1,),
                                               in_specs=[anyspec] * len(any_ops), out_specs=o_specs,
                                               scratch_shapes=scratch),
        out_shape=t_out,
        input_output_aliases={cache_at + i: cache_out + i for i in range(3)} if alias else {},
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=min(_bytes(staged) + (16 << 20), 60 << 20),
                                             disable_bounds_checks=True),
        interpret=True if interpret else False,
        name=f"mkb_c32_write-t{t}",
    )
    res = call(*smem_ops, *any_ops)
    return (res[0], *(res[1:] if alias else (kv, idx, sc)))


def c32_fused_call(plan, meta, qr, cand, kv, sc, me, *, row0, geom, interpret=False):
    """The c32 fused DCP attention alone (c32_split_layer's stage 12: msa_dcp_fused.fused_attend_and_merge(parts)
    body, OPT ...+ip, the lanes' lists merged in the body) as a parent call: rotated q bf16 [Hl, T, D], the
    exchanged parts cand f32 [lanes, T, 2 topk] (or the non-split merged candidates [T, 2 topk], mkb.c32_ns: "ip"
    is inert on 2-D candidates) -> attention out bf16 [T, Hl D]. Reads kv / sc (HBM-pinned)."""
    g = geom
    t, d, hl, topk = g.t, g.d, g.nq_heads, g.topk
    sl, bt, cu = meta[:3]
    axis = attn_stage.dcp_partner("x")
    fp = msa_dcp_fused.fused_attend_and_merge(
        plan.fsp[0], jnp.zeros((hl, t, d), BF16), kv, jnp.zeros(cand.shape, F32), sl, bt, cu,
        msa_fp4.with_row0(sc, row0), plan.hadamard, axis=axis, dcp=g.dcp, sm_scale=d ** -0.5, topk=topk,
        interpret=interpret, parts=True)
    assert fp.num_sp == 3 and len(fp.operands) == 12, (fp.num_sp, len(fp.operands))
    fused_bufs = stage.shapes([], [], fp.scratch) if interpret else []
    smem_ops = [me.reshape(1).astype(I32), *plan.fsp]
    staged = [qr, cand, plan.local_page, plan.local_limit, plan.base, plan.hadamard]
    any_ops = [*staged, plan.atable, *hbm_caches((kv, sc), interpret)]
    n_sp, n_st = len(smem_ops), len(staged)

    def parent(*refs):
        it = iter(refs)
        take = lambda n: [next(it) for _ in range(n)]  # noqa: E731
        me_s, *fsp = take(n_sp)
        st_h = take(n_st)
        atab, kv_r, sc_r = take(3)
        (out_h,) = take(1)
        st_v = take(n_st)
        attn_v, sem, osem, bar = take(4)
        fbufs = take(len(fused_bufs)) if interpret else None
        cps = [pltpu.make_async_copy(s, dd, sem.at[i]) for i, (s, dd) in enumerate(zip(st_h, st_v))]
        for c in cps:
            c.start()
        for c in cps:
            c.wait()
        axis.me_ref = me_s
        qr_v, cand_v, lp_v, ll_v, base_v, had_v = st_v
        with barrier(msa_dcp_fused, bar.at[0]):
            stage.run(fp.kern, [qr_v, cand_v, lp_v, ll_v, base_v, atab, kv_r, sc_r, had_v], [attn_v],
                      fp.scratch, lead=tuple(fsp), bufs=fbufs)
        c = pltpu.make_async_copy(attn_v, out_h, osem.at[0])
        c.start()
        c.wait()

    scratch = ([pltpu.VMEM(tuple(x.shape), x.dtype) for x in staged]
               + [pltpu.VMEM((t, hl * d), BF16), pltpu.SemaphoreType.DMA((n_st,)), pltpu.SemaphoreType.DMA((1,)),
                  pltpu.SemaphoreType.REGULAR((1,))] + list(fused_bufs))
    vmem = _bytes(staged) + t * hl * d * 2 + fp.vmem_limit + (8 << 20)
    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    call = pl.pallas_call(
        parent,
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=n_sp, grid=(1,),
                                               in_specs=[anyspec] * len(any_ops), out_specs=[anyspec],
                                               scratch_shapes=scratch),
        out_shape=[jax.ShapeDtypeStruct((t, hl * d), BF16)],
        compiler_params=pltpu.CompilerParams(collective_id=None, vmem_limit_bytes=min(vmem, 60 << 20),
                                             disable_bounds_checks=True),
        interpret=True if interpret else False,
        name=f"mkb_c32_fused-t{t}",
    )
    return call(*smem_ops, *any_ops)[0]


def c32_fallback_layer(plan, meta, qkv, cos_sin, qk_tab, kv, idx, sc, o_w, o_s, me, *, row0, geom,
                       interpret=False, alias_caches=None, debug=False):
    """The served c32 composition (mkb.c32_attn.served_attention_c32 + o_proj) with the write as c32_write_call:
    the large-class fallback of c32_split_or_fallback. meta: (seq_lens, block_tables, cu_q_lens, distribution).
    o_s: the o_proj weight scale ([H] or [1, H]). Returns (xa bf16 [T, H], kv, idx, sc[, attn bf16 [T, Hl D] if
    debug])."""
    g = geom
    t, d, hl, lanes = g.t, g.d, g.nq_heads, g.lanes
    sl, bt, cu, dist = meta
    q, k, v, iq, ik = qnr.qk_norm_rope(qkv, cos_sin, qk_tab, num_heads=hl, num_kv_heads=1, head_dim=d, eps=g.eps,
                                       q_head_major=True, interpret=interpret)
    alias = interpret if alias_caches is None else alias_caches
    iq, kv, idx, sc = c32_write_call(plan, k, v, ik, iq, kv, idx, sc, row0=row0, interpret=interpret,
                                     alias_caches=alias)
    # every later reader of the caches after the write (write-through: XLA does not see it; see c32_write_call),
    # reading them in HBM
    iq, kv, idx, sc = lax.optimization_barrier((iq, kv, idx, sc))
    kv, idx, sc = hbm_caches((kv, idx, sc), alias)
    vrank = plan.vrank.reshape(-1)[0]
    dr, lane = vrank % g.dcp, vrank // g.dcp
    heads = tar.group_exchange(iq[:, None], me, g.n, g.dcp, True).reshape(lanes, t, 1, d)
    index_q = jnp.transpose(heads[:, :, 0], (1, 0, 2))  # [T, lanes, D]
    parts = msa_dcp.split_candidates(index_q, idx, sl, bt, cu, dist, topk=g.topk, init_blocks=0, local_blocks=1,
                                     rank=dr, part=lane, parts=lanes, dcp=g.dcp, cache_heads=1,
                                     scale_cache=msa_fp4.with_row0(sc, row0), interpret=interpret)  # [lanes, T, 2K]
    cand = tar.group_exchange(parts.reshape(lanes, 1, t, -1), me, g.n, g.dcp, False)[:, 0]
    qr = msa_fp4.rotate_queries(q)
    att = c32_fused_call(plan, meta, qr, cand, kv, sc, me, row0=row0, geom=g, interpret=interpret)
    xa = oproj_stage.served_oproj_at(att, o_w, o_s.reshape(-1), interpret=interpret)
    return (xa, kv, idx, sc, att) if debug else (xa, kv, idx, sc)


def c32_split_or_fallback(plan, meta, qkv, cos_sin, qk_tab, kv, idx, sc, o_w, o_s, s_table, me, *, row0, geom,
                          interpret=False, alias_caches=None, debug=False, static_small=False, kv_layer=None,
                          sc_share=4):
    """lax.cond(plan.small_ok, c32_split_layer, c32_fallback_layer): the in-op large-class decision (small_ok is
    the same on every rank: it derives from cu_q_lens / distribution only, so every rank takes the same branch and
    the branches' collectives pair up). meta: (seq_lens, block_tables, cu_q_lens, distribution). Returns
    (xa, kv, idx, sc) as c32_split_layer (debug, interpreter only: + the attention output bf16 [T, Hl D])."""
    alias = interpret if alias_caches is None else alias_caches
    assert alias or not debug
    o_s2 = o_s.reshape(1, -1).astype(F32)

    def mkb(ops):
        q_, kv_, idx_, sc_ = ops
        xa, *rest = c32_split_layer(plan, meta[:3], q_, cos_sin, qk_tab, kv_, idx_, sc_, o_w, o_s2, s_table, me,
                                    row0=row0, geom=geom, interpret=interpret, alias_caches=alias, debug=debug,
                                    kv_layer=kv_layer, sc_share=sc_share)
        if debug:
            return (xa, *rest[:3], rest[3 + DEBUG_OUTPUTS.index("attn")])
        return (xa, *rest) if alias else xa

    def fallback(ops):
        if kv_layer is not None:  # the served composition takes per-layer caches (ROUTE_LARGE keeps it untraced)
            raise NotImplementedError("TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: the c32 in-op fallback (set "
                                      "TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE=1)")
        q_, kv_, idx_, sc_ = ops
        xa, *rest = c32_fallback_layer(plan, meta, q_, cos_sin, qk_tab, kv_, idx_, sc_, o_w, o_s, me, row0=row0,
                                       geom=geom, interpret=interpret, alias_caches=alias, debug=debug)
        return (xa, *rest) if alias else xa

    # A request needs more than LARGE_CLASS_ROWS folded index rows for the large class: a step of T rows folded
    # geom.n // geom.dcp times that cannot hold one takes the MKB branch statically (T is concrete per bucket here). The
    # in-op cond costs up to ~19 us/layer (mb16) where it remains.
    # static_small: the runner routes every step holding a large-class request off the MKB buckets
    # (TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE).
    if static_small or qkv.shape[0] * (geom.n // geom.dcp) <= LARGE_CLASS_ROWS:
        res = mkb((qkv, kv, idx, sc))
        return tuple(res) if alias else (res, kv, idx, sc)
    small_ok = jnp.asarray(plan.small_ok).reshape(-1)[0]
    res = lax.cond(small_ok, mkb, fallback, (qkv, kv, idx, sc))
    return tuple(res) if alias else (res, kv, idx, sc)
