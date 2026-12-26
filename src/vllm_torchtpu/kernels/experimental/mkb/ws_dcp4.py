# SPDX-License-Identifier: Apache-2.0
"""MKB c48 / c56 whole-step program, period form (W1 ws_dcp4): n_periods x nl DCP 4 decode layers in ONE parent
pallas_call per rank of the 8-rank TP mesh.

Per layer (lay = base + p * nl + j; j static, so the layer's scale row rows0[j] is static):
  dcp4_layer.attn_layer's stage bodies (rope -> lane kv gather (DCP 4 remote copies) -> fp4 write -> index q rows +
  indexer + score-row gather -> slot candidates -> q rotation -> the DCP 4 stage -> o_proj), the caches read at row
  lay of the layer-major stacks (scale stack row lay // sc_share), o_w / o_s / qk_tab rows lay DMA'd one layer
  ahead -> Kernel A + EP routed experts (ep_layer: AR1 -> add + norm -> router -> shared -> routed -> AR2, no
  redundant experts: moves none) with qkvn (the next layer's add + norm + qkv in the bucket's served form) ->
  carry (qkv [T, Nq] and residual [T, H] stay in VMEM across layers).
The step tables (prologue plan SMEM tables as scalar prefetch; rope matrices, fold source, candidate positions,
local pages / limits / base, hadamard, row mask in VMEM) are staged once per call. Loop: lax.fori_loop over periods,
nl static layer bodies per period (one copy of the code per j).

Numerics: per layer the same stage bodies as dcp4_layer.attn_layer + ep_tail (= ep_layer._parent): the reference
is the chain of per-layer layers_dcp4 / layers_call(ATTN_DCP4, tail) calls on the same arrays (bitwise).

Operands are layer-major stacks ([L, ...] per kind, row = lay, Period.offs maps other row spaces): qk_tab, o_w,
o_s, the KV / index caches, the scale cache (one row per sc_share = 2 layers), the MoE block's small operands /
router / shared expert / EP expert stacks (ws_period.EP_NAMES; moves a never-read stand-in), and per layer the NEXT
layer's qkvn weights (ws_period.NXT_NAMES).

Env (all same bits):
  MKB_WSD_VMEM_LIMIT_MIB  the parent's vmem_limit_bytes (AOT bisection / a tighter limit); default the estimate,
                          capped at ws_period.VMEM_CAP (63.9 MiB)
  MKB_WSD_SHARE_XA        (default 1) the o_proj output lands in the residual ping-pong's free half (ws_period)
  MKB_WSD_BORROW          (default 1) the routed stream's gathered rows live in the o_w buffer (dead from the o_proj
                          until the next layer's o_w lands; that prefetch then starts after Kernel A)
  MKB_WSD_ATT_SCOPED      (default 1 on TPU) the attention phase's buffers in one per-layer scope
"""

import functools
import os

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk
from vllm_torchtpu.kernels.experimental.mkb import dcp4_layer, dcp4_stage, ep_layer, indexer_loop, oproj_stage
from vllm_torchtpu.kernels.experimental.mkb import rotate_stage, stage, ws_period
from vllm_torchtpu.kernels.experimental.mkb import ep_routed as epr
from vllm_torchtpu.kernels.experimental.mkb.c32_layer import _bytes, hbm_caches
from vllm_torchtpu.kernels.experimental.mkb.layer import barrier
from vllm_torchtpu.models.minimax_m3.kernels import e4m3_dot, msa, msa_dcp, msa_dcp_fused, msa_fp4, msa_write
from vllm_torchtpu.models.minimax_m3.kernels import qk_norm_rope as qnr
from vllm_torchtpu.models.minimax_m3.kernels.msa_write import _hadamard

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
EP_NAMES, NXT_NAMES, Period = ws_period.EP_NAMES, ws_period.NXT_NAMES, ws_period.Period
VMEM_LIMIT_ENV = "MKB_WSD_VMEM_LIMIT_MIB"
SC_SHARE = 2  # dcp4: one scale page row per 2 layers (msa_fp4.layers_per_scale_page(2))


class _Row:
    """A [1, N] VMEM ref read as the [N] scale vector e4m3_dot._widen_kernel indexes (s_ref[block])."""

    def __init__(self, ref):
        self.ref = ref

    def __getitem__(self, idx):
        return self.ref[0, idx]


def _on(name, default):
    return os.environ.get(name, default) == "1"


def ka_scope_ws(spec, t):
    """Kernel A's phase layout for a ws parent: the per-T knobs without "o" (the parent holds the o_proj partial and
    the residual in VMEM; ka_scope_knobs: o is ep_moe only). Same bits for every set."""
    return frozenset(ep_layer.ka_scope_knobs(spec, t)) - {"o"}


def ws_dcp4_call(plan, meta, qkv0, res0, cos_sin, qk_tab, kv, idx, sc, o_w, o_s, me, dcp_rank, ep_ops, nxt_ops,
                 *, period, geom, ep, ar_tab=None, ovl=None, interpret=False, alias_caches=None, negctl=False):
    """period.layers c48 / c56 decode layers per rank in one call. plan = prologue.StepPlan (PrologueCfg dcp4,
    index_heads G), meta = (seq_lens, block_tables, cu_q_lens), qkv0 [T, Nq] bf16 the first layer's qkv, res0 [T, H]
    bf16 its residual, cos_sin [T, 64] bf16; qk_tab [L, 11, D] f32, kv / idx [L, ...], sc [L / sc_share, ...] the
    layer-major caches; o_w [L, Hl D, H] e4m3, o_s [L, H] (power of two); me i32[1] the TP rank, dcp_rank i32[1];
    ep_ops: EP_NAMES stacks (nw [L, 1, H] f32, bias [L, 1, E] f32, s1 [L, 1, 2 Is] f32, s2 [L, 1, H] f32,
    gate [L, E, H], w1s [L, H, 2 Is], w2s [L, Is, H], w13 / s13 / w2 / s2e [L, G, ...], moves [L, 2] i32 never read);
    nxt_ops: NXT_NAMES stacks, row l = the qkvn weights of the layer after l (nw2 [L, 1, H] f32, wq [L, H, Nq],
    sq [L, 1, Nq] f32); geom a dcp4_layer.Dcp4Geom; ep: ep_layer.EpMoe built with nq = Nq, num_moves 0 and a ka_scope
    without "o" (ka_scope_ws); ar_tab: its AR layout table. negctl (testing only): layer base + 1 reads the KV stack row
    of layer base (a deliberate mutation; the bitwise test must fail).
    Returns (qkv [T, Nq] of the layer after the last, residual [T, H], kv, idx, sc)."""
    g, P = geom, period
    t, d, hl, dcp, gh = g.t, g.d, g.nq_heads, g.dcp, g.g
    nrows = gh * t
    assert P.nl % 2 == 0 and len(P.rows0) == P.nl, P
    assert P.sc_share == SC_SHARE, P
    assert plan.num_tokens == t, (plan.num_tokens, t)
    assert plan.fold_src is not None and plan.cand_pos is not None, "prologue: PrologueCfg(dcp4=True, index_heads=G)"
    assert plan.write_fp4 and t % 16 == 0 and t % (8 * g.reps) == 0, t
    assert ep.geom.num_moves == 0, "ws_dcp4: no redundant experts (moves none)"
    assert sc.shape[0] * P.sc_share >= kv.shape[0], (sc.shape, kv.shape, P.sc_share)
    alias = interpret if alias_caches is None else alias_caches
    sl, bt, cu = meta
    kv1, idx1, sc1 = kv[0], idx[0], sc[0]
    page = msa.page_size(kv1)
    topk = g.topk
    pages = plan.table.shape[0] // sl.shape[0]
    nq = qkv0.shape[1]
    has_tab = ep.hier is not None
    n_ranks = ep.geom.ep  # TP ranks (the program entry round)
    assert not has_tab or ar_tab is not None, "hier / RH AR needs ar_tab"

    # ---- stage parts (static bodies), one set per static scale row ----
    zt = jnp.zeros((t,), I32)
    k0 = jnp.zeros((t, gh, d), BF16)
    axis = dcp4_stage.lane_axis("x", dcp)
    wps, sps = {}, {}
    for r0 in sorted(set(P.rows0)):
        wps[r0] = msa_write.write_fp4_runs(kv1, idx1, sc1, r0, k0, k0, k0[:, 0], zt, zt, max_runs=plan.max_runs,
                                           parts=True)
        sps[r0] = dcp4_stage.stage_parts(t, hl, d, BF16, kv1, msa_fp4.with_row0(sc1, r0), plan.attn_table,
                                         gh * 2 * topk, axis=axis, dcp=dcp, sm_scale=d ** -0.5, topk=topk, merge=True,
                                         interpret=interpret)
    sp0 = sps[P.rows0[0]]
    width = -(-pages // plan.pages_per_step) * plan.pages_per_step
    cp = msa_dcp.decode_candidates_parts(nrows, width, block_size=page, topk=topk, init_blocks=0, local_blocks=1,
                                         dcp=dcp, depth=envs.TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS)
    assert cp["pos_lanes"] == plan.cand_pos.shape[1], (cp["pos_lanes"], plan.cand_pos.shape)
    idx_scratch, v3 = indexer_loop.plan_config(dcp4_layer._IdxPlan(plan), idx1.shape, idx1.dtype, plan.table.shape,
                                               plan.table.dtype)
    idx_out = pltpu.VMEM((plan.max_tiles * plan.block_q, width), F32)
    qrows_shape = pltpu.VMEM((nrows + plan.q_pad, d), F32)
    rope = functools.partial(qnr._kernel, num_heads=hl, num_kv_heads=1, head_dim=d, rotary_dim=g.rotary, eps=g.eps,
                             q_head_major=True, rotate_q=False)
    onehot = dcp4_layer.fold_onehot(nrows)
    oform = dcp4_layer.oproj_form(t, hl * d, g.h)
    if oform not in ("split_bf16", "widen_kernel"):
        raise NotImplementedError(f"ws_dcp4: the served o_proj form {oform!r} at T{t} is not mirrored in kernel")
    L = o_w.shape[0]
    # [L, 1, H] (a row slice of an untiled leading dim; widen reads the bf16 row through _Row)
    o_s_op = o_s.reshape(L, 1, -1).astype(BF16 if oform == "widen_kernel" else F32)

    # ---- Kernel A (EP MoE + qkvn) ----
    parts = ep.ka_parts
    hbm_kind = [s is not None and getattr(s, "memory_space", None) in (pltpu.HBM, pl.ANY) for s in parts.in_specs]
    assert not hbm_kind[0] and not hbm_kind[1], "ws_dcp4: Kernel A's xa / residual in VMEM (ka_scope without o)"
    ovl = epr.overlap_knobs(ovl, t)
    share_xa = _on("MKB_WSD_SHARE_XA", "1")
    borrow = _on("MKB_WSD_BORROW", "1")
    if borrow:
        xr = -(-ep.geom.rows // 16) * 16
        borrow = o_w.dtype.itemsize == 1 and o_w.shape[1] // 2 >= xr and o_w.shape[2] == g.h
    att_scoped = _on("MKB_WSD_ATT_SCOPED", "1") and not interpret

    # ---- operands ----
    smem_ops = [me.reshape(1).astype(I32), dcp_rank.reshape(1).astype(I32), plan.num_runs, plan.run_page,
                plan.run_lo, plan.run_hi, plan.run_tok0, plan.work, plan.tile_info, plan.seq_pages, plan.nwork,
                plan.col_rows.astype(I32), plan.fold_src.astype(I32)]
    if has_tab:
        smem_ops.append(jnp.asarray(ar_tab, I32))
    n_sp = len(smem_ops)
    partner, factors = (jnp.asarray(m, BF16) for m in qnr._rope_matrices(d, g.rotary))
    staged = [qkv0, cos_sin, partner, factors, plan.fold_src.reshape(-1, 1).astype(I32), plan.cand_pos,
              plan.local_page, plan.local_limit, plan.base, res0, jnp.ones((t, 1), F32)]
    n_staged = len(staged)
    ep_list = [ep_ops[k] for k in EP_NAMES]
    nxt_list = [nxt_ops[k] for k in NXT_NAMES]
    any_ops = [*staged, plan.table, plan.attn_table, *hbm_caches((kv, idx, sc), alias), qk_tab.astype(F32), o_w,
               o_s_op, *ep_list, *nxt_list]
    cache_at = n_sp + n_staged + 2

    def parent(*refs):
        it = iter(refs)
        take = lambda k: [next(it) for _ in range(k)]  # noqa: E731
        sm = take(n_sp)
        me_s, dr_s = sm[:2]
        runs_s = sm[2:7]
        work_s, tinfo_s, spages_s, nwork_s, col_s, src_s = sm[7:13]
        tab_s = sm[13] if has_tab else None
        staged_h = take(n_staged)
        itab, atab, kv_in, idx_in, sc_in, qt_h, ow_h, os_h = take(8)
        e = dict(zip(EP_NAMES, take(len(EP_NAMES))))
        nx = dict(zip(NXT_NAMES, take(len(NXT_NAMES))))
        qkv_out, res_out = take(2)
        kv_r0, idx_r0, sc_r0 = take(3) if alias else (kv_in, idx_in, sc_in)
        (aparts_v,) = take(1)  # the stage's attention out (a VMEM output: the served body's aligned 8-row stores)
        # scratch
        staged_v = take(n_staged)
        (qkv_v, cs_v, pa_v, fa_v, src_v, cpos_v, lp_v, ll_v, base_v, res_a, mask_v) = staged_v
        (ssem, psem, gsend, grecv, bar, osem) = take(6)
        res_b, qt_v, ow_v, os_v, had_v = take(5)
        stage_bufs = take(len(stage_scr))
        att_bufs = None if att_scoped else take(len(att_vmem))
        axis.me_ref = me_s
        hmat = _hadamard(d)
        res_c = (res_a, res_b)

        # ---- once per call: staged operands ----
        cps = [pltpu.make_async_copy(h, v, ssem.at[i]) for i, (h, v) in enumerate(zip(staged_h, staged_v))]
        for c in cps:
            c.start()

        def ow_copy(lay):
            return [pltpu.make_async_copy(ow_h.at[P.row("o_w", lay)], ow_v, psem.at[0]),
                    pltpu.make_async_copy(os_h.at[P.row("o_s", lay)], os_v, psem.at[1]),
                    pltpu.make_async_copy(qt_h.at[P.row("qkt", lay)], qt_v, psem.at[2])]

        for c in ow_copy(P.base):
            c.start()
        # Program entry round on the call's barrier semaphore (collective id): after it every rank is inside this
        # program, so the per-stage REGULAR scratch rounds cannot be signalled from a peer's later program into
        # this rank's earlier one (ws_period's entry round).
        if not interpret:
            bsem = pltpu.get_barrier_semaphore()
            for dev in range(n_ranks):
                pl.semaphore_signal(bsem, inc=1, device_id=(dev,), device_id_type=pl.DeviceIdType.MESH)
            pl.semaphore_wait(bsem, n_ranks)
        for c in cps:
            c.wait()
        had_v[...] = msa_dcp_fused._sylvester(d, BF16)

        def layer(lay, j):
            r0 = P.rows0[j]
            wp, sp = wps[r0], sps[r0]
            kr = P.row("kv", lay)
            if negctl and j == 1:  # deliberate mutation (negative control): layer base + 1 reads layer base's rows
                kr = jnp.where(lay == P.base + 1, kr - 1, kr)
            kv_r, idx_r, sc_r = kv_r0.at[kr], idx_r0.at[kr], sc_r0.at[kr // P.sc_share]
            pf = ow_copy(lay)
            pf[2].wait()  # qk_tab (started one layer ahead)
            xa_r = res_c[1 - j % 2] if share_xa else xa_v_p[0]

            def next_ow():
                @pl.when(lay + 1 < P.base + P.layers)
                def _():
                    for c in ow_copy(lay + 1):
                        c.start()

            def attn_phase(*bufs):
                (q_v, k_v, v_v, iq_v, ik_v, kg_v, vg_v, iqg_v, kw_v, vw_v, scores_v, cand_v, qrot_v, attn_v) = bufs
                # 1. qk_norm_rope
                stage.run(rope, [qkv_v, cs_v, qt_v, pa_v, fa_v], [q_v, k_v, v_v, iq_v, ik_v], ())
                # 2. K / V / index q gather over the lane (copies in flight under the q rotation)
                dcp4_layer.lane_barrier(bar.at[0], dr_s[0], axis, dcp, interpret)
                gather_wait = dcp4_layer.kv_gather(dr_s, (k_v, v_v, iq_v), (kg_v, vg_v, iqg_v), gsend, grecv, axis,
                                                   dcp=dcp, reps=g.reps, interpret=interpret)
                # 8. q rotation (under the gather)
                for i in range(hl):
                    qrot_v[i] = rotate_stage.rotate_rows(q_v[i], hmat)
                gather_wait()
                # 3. fp4 KV / index write (write-through)
                for hh in range(gh):
                    kw_v[:, hh * d:(hh + 1) * d] = kg_v[hh]
                    vw_v[:, hh * d:(hh + 1) * d] = vg_v[hh]
                stage.run(wp["kern"], [kw_v, vw_v, ik_v, kv_r, idx_r, sc_r], [kv_r, idx_r, sc_r], wp["scratch"],
                          lead=tuple(runs_s))

                # 4. - 6. q rows, indexer (resident scores) and the folded rows' score-row gather
                def idx_region(qrows_v, out_v, *scr):
                    dcp4_layer.qrows_body(iqg_v, src_v, src_s, qrows_v, hmat, onehot=onehot)
                    indexer_loop.block_scores_loop_body(work_s, tinfo_s, spages_s, nwork_s, qrows_v, idx_r, itab,
                                                        out_v, *scr, block_q=plan.block_q, **v3)

                    def row(i, carry):
                        scores_v[pl.ds(i, 1), :] = out_v[pl.ds(col_s[i], 1), :]
                        return carry
                    lax.fori_loop(0, nrows, row, 0)
                pl.run_scoped(idx_region, qrows_shape, idx_out, *idx_scratch)

                # 7. slot candidates, then the packed [T, G 2 topk]
                def cand_region(packed_v):
                    stage.run(cp["kern"], [cpos_v, scores_v], [packed_v], cp["scratch"], lead=(dr_s,))
                    for hh in range(gh):
                        cand_v[:, hh * 2 * topk:(hh + 1) * 2 * topk] = packed_v[pl.ds(hh * t, t), :]
                pl.run_scoped(cand_region, pltpu.VMEM((nrows, 2 * topk), F32))

                # 9. the DCP 4 stage
                kern = functools.partial(sp.kern, barrier_sem=bar.at[1])

                def stage_region(lse_v, bufs=None):
                    stage.run(kern, [qrot_v, cand_v, lp_v, ll_v, base_v, atab, kv_r, sc_r, had_v],
                              [attn_v, aparts_v, lse_v], sp.scratch, lead=(dr_s,), bufs=bufs)
                if interpret:
                    stage_region(stage_bufs[0], stage_bufs[1:])
                else:
                    pl.run_scoped(stage_region, lse_shape)
                # 10. o_proj (o_w / o_s started one layer ahead), then the next layer's DMAs (under the MoE block)
                pf[0].wait()
                pf[1].wait()
                if oform == "split_bf16":
                    xa_r[...] = oproj_stage.oproj_split(attn_v[...], ow_v[...], os_v[...], scale="pow2")
                else:
                    e4m3_dot._widen_kernel(attn_v, ow_v, _Row(os_v), xa_r)
                if not borrow:
                    next_ow()

            if att_scoped:
                pl.run_scoped(attn_phase, *att_vmem)
            else:
                attn_phase(*att_bufs)

            # 11. Kernel A + EP routed + qkvn: residual res_c[j % 2] -> res_c[1 - j % 2], qkv -> qkv_v
            er = P.row("w13", lay)
            R = lambda k: P.row(k, lay)  # noqa: E731

            def ka(ring=None):
                rhook = ep_layer.routed_hook(ep, e["w13"].at[er], e["s13"].at[er], e["w2"].at[er], e["s2e"].at[er],
                                             e["moves"].at[er], ovl=ovl, ring=ring,
                                             x_buf=ow_v.bitcast(BF16).at[pl.ds(0, xr)] if borrow else None)
                kern = functools.partial(parts.kern, routed=rhook)
                vm = [xa_r, res_c[j % 2], None, None, mask_v] + [None] * 10
                hb = [None, None, e["nw"].at[R("nw")], e["bias"].at[R("bias")], None, e["s1"].at[R("s1")],
                      e["s2"].at[R("s2")], e["gate"].at[R("gate")], e["w1s"].at[R("w1s")], e["w2s"].at[R("w2s")],
                      None, None, nx["nw2"].at[R("nw2")], nx["wq"].at[R("wq")], nx["sq"].at[R("sq")]]
                ops = []
                for i, (v, h) in enumerate(zip(vm, hb)):
                    if v is not None:
                        ops.append(v)
                    elif h is not None:
                        ops.append(h if hbm_kind[i] else stage.ToVmem(h))
                    else:
                        ops.append(None)
                with barrier(mk, bar.at[2]):  # Kernel A's entry round on its own REGULAR semaphore
                    stage.run(kern, ops, [qkv_v, res_c[1 - j % 2]], parts.scratch, lead=(None, tab_s),
                              scope="mk_s20_ka_copyin")

            if "s" in ovl and epr.spec_chunks(ep.geom):
                def with_ring(w, s_, sem):
                    k = epr.spec_start(ep.geom, e["w13"].at[er], e["s13"].at[er], w, s_, sem)
                    ka((w, s_, sem, k))
                pl.run_scoped(with_ring, *ep_layer.ring_shapes(ep))
            else:
                ka()
            if borrow:  # the o_w buffer held the routed rows until here
                next_ow()

        xa_v_p = take(1) if not share_xa else None

        def period_body(p, carry):
            for j in range(P.nl):
                layer(P.base + p * P.nl + j, j)
            return carry
        lax.fori_loop(0, P.n, period_body, 0)
        # nl is even: the last layer's residual is in res_a
        out = [pltpu.make_async_copy(qkv_v, qkv_out, osem.at[0]), pltpu.make_async_copy(res_a, res_out, osem.at[1])]
        for c in out:
            c.start()
        for c in out:
            c.wait()

    staged_scratch = [pltpu.VMEM(tuple(x.shape), x.dtype) for x in staged]
    sems = [pltpu.SemaphoreType.DMA((n_staged,)), pltpu.SemaphoreType.DMA((3,)),
            pltpu.SemaphoreType.DMA((3, dcp)), pltpu.SemaphoreType.DMA((3, dcp)),  # kv gather send / recv
            pltpu.SemaphoreType.REGULAR((3,)),                 # barrier rounds: kv gather, stage, Kernel A
            pltpu.SemaphoreType.DMA((2,))]
    persist = [pltpu.VMEM((t, g.h), BF16),                     # residual ping-pong (b)
               pltpu.VMEM(tuple(qk_tab.shape[1:]), F32),       # qk_tab of the layer
               pltpu.VMEM(tuple(o_w.shape[1:]), o_w.dtype),    # o_w (one layer)
               pltpu.VMEM(tuple(o_s_op.shape[1:]), o_s_op.dtype),
               pltpu.VMEM((d, d), BF16)]                       # hadamard (the stage's unrotation)
    att_vmem = [pltpu.VMEM((hl, t, d), BF16),                  # q
                *[pltpu.VMEM((t, d), BF16)] * 4,               # k, v, iq, ik
                *[pltpu.VMEM((gh, t, d), BF16)] * 3,           # gathered k, v, index q
                *[pltpu.VMEM((t, gh * d), BF16)] * 2,          # the write's k / v rows [T, G D]
                pltpu.VMEM((nrows, width), F32),               # gathered scores
                pltpu.VMEM((t, gh * 2 * topk), F32),           # packed candidates
                pltpu.VMEM((hl, t, d), BF16),                  # rotated q
                pltpu.VMEM((t, hl * d), BF16)]                 # attention out
    lse_shape = pltpu.VMEM(tuple(sp0.out_shape[2].shape), sp0.out_shape[2].dtype)
    stage_scr = [lse_shape, *stage.shapes([], [], sp0.scratch)] if interpret else []
    xa_scr = [] if share_xa else [pltpu.VMEM((t, g.h), BF16)]
    scratch = staged_scratch + sems + persist + stage_scr + ([] if att_scoped else att_vmem) + xa_scr

    # VMEM: persistent + max(attention scope + its largest inner scope, Kernel A scope)
    idx_bytes = indexer_loop.scratch_shapes(idx1.shape, idx1.dtype, plan.table.shape, plan.table.dtype,
                                            block_q=plan.block_q, pages_per_step=plan.pages_per_step,
                                            slots=plan.idx_slots, defer=v3["defer"])[1] + _bytes([idx_out, qrows_shape])
    persist_bytes = _bytes(staged) + _bytes(persist) + _bytes(xa_scr) + _bytes([sp0.out_shape[1]])
    att_bytes = _bytes(att_vmem)
    ka_bytes = parts.vmem_used + ep.sparts["vmem_bytes"] - (xr * g.h * 2 if borrow else 0)
    vmem = persist_bytes + max(att_bytes + max(idx_bytes, max(s.vmem_bytes for s in sps.values()), cp["vmem_bytes"]),
                               ka_bytes) + (8 << 20)
    vmem = min(vmem, ws_period.VMEM_CAP)
    if os.environ.get(VMEM_LIMIT_ENV):
        vmem = int(float(os.environ[VMEM_LIMIT_ENV]) * (1 << 20))
    if os.environ.get("MKB_WSD_VMEM_DEBUG") == "1":
        print(f"WSD_VMEM t{t} L{P.layers} nl{P.nl} persist {persist_bytes / 2**20:.2f} att {att_bytes / 2**20:.2f} "
              f"idx {idx_bytes / 2**20:.2f} stage {max(s.vmem_bytes for s in sps.values()) / 2**20:.2f} "
              f"cand {cp['vmem_bytes'] / 2**20:.2f} ka {ka_bytes / 2**20:.2f} limit {vmem / 2**20:.2f} MiB "
              f"borrow {borrow} share_xa {share_xa} oform {oform}", flush=True)

    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    t_out = [jax.ShapeDtypeStruct((t, nq), BF16), jax.ShapeDtypeStruct((t, g.h), BF16)]
    if alias:
        t_out += [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (kv, idx, sc)]
    t_out.append(sp0.out_shape[1])
    call = pl.pallas_call(
        parent,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=n_sp, grid=(1,), in_specs=[anyspec] * len(any_ops),
            out_specs=[anyspec] * (len(t_out) - 1) + [pl.BlockSpec(memory_space=pltpu.VMEM)],
            scratch_shapes=scratch),
        out_shape=t_out,
        input_output_aliases={cache_at + i: 2 + i for i in range(3)} if alias else {},
        compiler_params=pltpu.CompilerParams(collective_id=None if interpret else parts.collective_id,
                                             vmem_limit_bytes=vmem, disable_bounds_checks=True,
                                             disable_semaphore_checks=True),
        interpret=True if interpret else False,
        name=f"mkb_ws_dcp4-t{t}-l{P.layers}-nl{P.nl}",
    )
    res = call(*smem_ops, *any_ops)
    caches = list(res[2:5]) if alias else [kv, idx, sc]
    return (res[0], res[1], *caches)


def ep_stage_dcp4(t, *, n, h, f, e, is2, num_experts, local, nq, gate_dtype, sw_dtype, scale_pairs, rank_axis="x",
                  chunk=1536, slots=3, ar=None, interpret=False, scope=None, row_chunk=None, ka_scope=None,
                  qkvn_form=None, qkvn_late=True):
    """The EpMoe of ws_dcp4_call: dcp4_layer.ep_tail's stage (no redundant experts, skip_padded) with Kernel A's
    phase layout minus "o" (ka_scope_ws)."""
    if qkvn_form is None:
        qkvn_form = ep_layer.serving_qkvn_form(t, nq, h)
    form = None if ar in (None, "flat") else (ar[5:] if ar.startswith("hier_") else ar)
    return ep_layer.ep_stage(n=n, t=t, h=h, f=f, e=e, is2=is2, num_experts=num_experts, local=local, groups=local,
                             num_moves=0, rank_axis=rank_axis, topk=4, routed_scale=2.0, eps=1e-6, chunk=chunk,
                             slots=slots, gate_dtype=gate_dtype, sw_dtype=sw_dtype, nq=nq, qkvn_eps=1e-6,
                             scale_pairs=scale_pairs, refine=0, skip_padded=True, hier=form, interpret=interpret,
                             scope=scope, qkvn_late=qkvn_late, row_chunk=row_chunk,
                             ka_scope="+".join(sorted(ka_scope_ws(ka_scope, t))), qkvn_form=qkvn_form)
