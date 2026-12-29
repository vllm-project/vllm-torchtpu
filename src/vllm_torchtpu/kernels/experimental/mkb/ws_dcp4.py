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
  MKB_WSD_STAGE_PRE       (default off) "+"-joined: bar = one lane round per layer: the DCP 4 stage's entry round is
                          folded into the KV gather's (the stage's peer-written buffers / semaphores,
                          dcp4_stage.REMOTE_SCRATCH, live in the attention scope from that round on); nobar = no lane
                          round at all: the gather's landing buffers and the stage's peer-written scratch persist for
                          the call (a peer starts layer l + 1's copies only once it holds the second all-reduce of
                          layer l, which carries every rank's contribution sent after its attention of layer l: the
                          landing buffers are dead by then); q (with bar / nobar) = the stage's query-head copies
                          start right after the q rotation (under the write / indexer / candidates) instead of at the
                          stage entry (dcp4_stage.start_q). "1" = bar+q. Same copies, same bits.
  MKB_WSD_OW_SCOPED       (default 0) the o_proj weight / scale of the layer in the attention phase's scope, DMA'd at the
                          layer's attention entry (under rope / gather / indexer / stage, waited at the o_proj) instead
                          of a persistent buffer prefetched a layer ahead: 6.3 MiB less VMEM in Kernel A's phase (one
                          routed row chunk at T192). Implies MKB_WSD_BORROW 0 (that buffer is gone during Kernel A).
  MKB_WSD_PROBE           timing only (wrong numbers): "stage_local" = the DCP 4 stage's copies go to this rank itself
                          (dcp4_stage local: no communication, no stage round) -> the stage's exposed communication.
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
from vllm_torchtpu.kernels.experimental.mkb import refswitch, rotate_stage, stage, ws_period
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


def _sc(name):
    """MKB_KA_SCOPES=1 (profiling): a named scope = a Mosaic trace region under libtpu
    --xla_enable_custom_call_region_trace=true; same code and bits otherwise."""
    import contextlib
    return jax.named_scope(name) if os.environ.get("MKB_KA_SCOPES", "") == "1" else contextlib.nullcontext()


def _listed(x):
    return isinstance(x, (list, tuple))


def stage_pre_knobs(spec=None):
    """MKB_WSD_STAGE_PRE -> knobs (frozenset of "bar", "nobar", "q")."""
    raw = os.environ.get("MKB_WSD_STAGE_PRE", "") if spec is None else spec
    raw = "bar+q" if raw == "1" else "" if raw == "0" else raw
    knobs = frozenset(k for k in raw.replace(",", "+").split("+") if k)
    assert not knobs - {"bar", "nobar", "q"} and len(knobs & {"bar", "nobar"}) <= 1, f"MKB_WSD_STAGE_PRE={raw!r}"
    assert "q" not in knobs or knobs & {"bar", "nobar"}, f"MKB_WSD_STAGE_PRE={raw!r}: q needs bar / nobar"
    return knobs


def ka_scope_ws(spec, t):
    """Kernel A's phase layout for a ws parent: the per-T knobs without "o" (the parent holds the o_proj partial and
    the residual in VMEM; ka_scope_knobs: o is ep_moe only). Same bits for every set."""
    return frozenset(ep_layer.ka_scope_knobs(spec, t)) - {"o"}


def ws_dcp4_call(plan, meta, qkv0, res0, cos_sin, qk_tab, kv, idx, sc, o_w, o_s, me, dcp_rank, ep_ops, nxt_ops,
                 *, period, geom, ep, ar_tab=None, ovl=None, interpret=False, alias_caches=None, negctl=False,
                 aux_rows=(), valid=None, stage_pre=None, ow_scoped=None, base=None):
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
    Served (per-layer) caches: kv / idx lists of the call's layers' own arrays (entry i = layer base + i) and sc the
    list of their scale page arrays (entry i = layers base + 2 i, base + 2 i + 1; base even): each layer's refs are
    chosen per DMA (refswitch.SwitchRef), the caches stay where the served ops keep them.
    aux_rows: layers (lay values) after which the residual stream (the served aux hidden state: Kernel A's qkvn hands
    the residual) is also written out, in order, as a last output aux [len(aux_rows), T, H] bf16. valid: the step's
    real row count (i32 scalar): Kernel A's row mask rows < valid (dcp4_layer.ep_tail's mask), None = every row.
    stage_pre / ow_scoped: MKB_WSD_STAGE_PRE / MKB_WSD_OW_SCOPED for this call (None: the env).
    base: the call's first layer as a traced i32 scalar (an SMEM operand) instead of the static period.base, so one
    compiled program serves every call of a step (listed operands only: the stack rows stay static-offset maps of
    lay; aux_rows then name candidate layers, the aux rows of a call whose layers miss them are left unwritten).
    Returns (qkv [T, Nq] of the layer after the last, residual [T, H], kv, idx, sc[, aux]) (kv / idx / sc as given:
    stacks or lists)."""
    g, P = geom, period
    t, d, hl, dcp, gh = g.t, g.d, g.nq_heads, g.dcp, g.g
    nrows = gh * t
    assert P.nl % 2 == 0 and len(P.rows0) == P.nl, P
    assert P.sc_share == SC_SHARE, P
    assert plan.num_tokens == t, (plan.num_tokens, t)
    assert plan.fold_src is not None and plan.cand_pos is not None, "prologue: PrologueCfg(dcp4=True, index_heads=G)"
    assert plan.write_fp4 and t % 16 == 0 and t % (8 * g.reps) == 0, t
    listed = _listed(kv)
    if listed:
        assert len(kv) == len(idx) == P.layers and len(sc) * P.sc_share == P.layers and P.base % P.sc_share == 0, (
            len(kv), len(idx), len(sc), P)
        kv, idx, sc = list(kv), list(idx), list(sc)
    else:
        assert sc.shape[0] * P.sc_share >= kv.shape[0], (sc.shape, kv.shape, P.sc_share)
    alias = interpret if alias_caches is None else alias_caches
    sl, bt, cu = meta
    kv1, idx1, sc1 = kv[0], idx[0], sc[0]
    n_kv, n_sc = (len(kv), len(sc)) if listed else (1, 1)
    aux_rows = tuple(int(r) for r in aux_rows)
    dyn_base = base is not None
    assert dyn_base or all(P.base <= r < P.base + P.layers for r in aux_rows), (aux_rows, P)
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
    wpre = stage_pre_knobs(stage_pre)
    nobar = "nobar" in wpre
    pre = frozenset({"bar"} | (wpre & {"q"})) if wpre else frozenset()  # the stage's knobs
    probe = frozenset(x for x in os.environ.get("MKB_WSD_PROBE", "").split("+") if x)
    assert probe <= {"stage_local"}, probe
    stage_local = "stage_local" in probe and not interpret
    wps, sps = {}, {}
    for r0 in sorted(set(P.rows0)):
        wps[r0] = msa_write.write_fp4_runs(kv1, idx1, sc1, r0, k0, k0, k0[:, 0], zt, zt, max_runs=plan.max_runs,
                                           parts=True)
        sps[r0] = dcp4_stage.stage_parts(t, hl, d, BF16, kv1, msa_fp4.with_row0(sc1, r0), plan.attn_table,
                                         gh * 2 * topk, axis=axis, dcp=dcp, sm_scale=d ** -0.5, topk=topk, merge=True,
                                         interpret=interpret, pre=pre, local=stage_local)
    sp0 = sps[P.rows0[0]]
    # pre "bar": the stage's peer-written scratch lives in the attention phase (allocated before the lane round)
    hoist = dcp4_stage.REMOTE_SCRATCH if pre else ()
    hoist_shapes = [sp0.scratch[i] for i in hoist]
    for sp_ in sps.values():
        assert [sp_.scratch[i] for i in hoist] == hoist_shapes, "stage scratch differs across scale rows"

    def stage_scratch(sp_, held):
        """sp_.scratch with the hoisted entries as the parent's refs (stage.Given)."""
        if not hoist:
            return sp_.scratch
        it = iter(held)
        return tuple(stage.Given(next(it)) if i in hoist else x for i, x in enumerate(sp_.scratch))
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
    # o_w / o_s: [L, ...] stacks or per-layer lists (entry i = layer base + i, chosen per DMA); a replicated o_proj
    # weight [blocks, Hl D, H] (TPU_MINIMAX_M3_SP_A2A_OPROJ=replicate) is read at block 0 (dcp4_layer's form)
    ow_listed = _listed(o_w)
    s_dt = BF16 if oform == "widen_kernel" else F32
    if ow_listed:
        assert len(o_w) == len(o_s) == P.layers, (len(o_w), len(o_s), P)
        o_w = list(o_w)
        ow1 = o_w[0]
        o_s_op = [x.reshape(1, -1).astype(s_dt) for x in o_s]
        os1 = o_s_op[0]
    else:
        ow1 = o_w[0]
        # [L, 1, H] (a row slice of an untiled leading dim; widen reads the bf16 row through _Row)
        o_s_op = o_s.reshape(o_w.shape[0], 1, -1).astype(s_dt)
        os1 = o_s_op[0]
    ow_blocks = ow1.ndim == 3
    ow2 = tuple(ow1.shape[-2:])
    n_ow = len(o_w) if ow_listed else 1

    # ---- Kernel A (EP MoE + qkvn) ----
    parts = ep.ka_parts
    hbm_kind = [s is not None and getattr(s, "memory_space", None) in (pltpu.HBM, pl.ANY) for s in parts.in_specs]
    assert not hbm_kind[0] and not hbm_kind[1], "ws_dcp4: Kernel A's xa / residual in VMEM (ka_scope without o)"
    ovl = epr.overlap_knobs(ovl, t)
    share_xa = _on("MKB_WSD_SHARE_XA", "1")
    borrow = _on("MKB_WSD_BORROW", "1")
    ow_scoped = _on("MKB_WSD_OW_SCOPED", "0") if ow_scoped is None else bool(ow_scoped)
    borrow = borrow and not ow_scoped
    if borrow:
        xr = -(-ep.geom.rows // 16) * 16
        borrow = ow1.dtype.itemsize == 1 and ow2[0] // 2 >= xr and ow2[1] == g.h
    att_scoped = _on("MKB_WSD_ATT_SCOPED", "1") and not interpret

    # ---- operands ----
    smem_ops = [me.reshape(1).astype(I32), dcp_rank.reshape(1).astype(I32), plan.num_runs, plan.run_page,
                plan.run_lo, plan.run_hi, plan.run_tok0, plan.work, plan.tile_info, plan.seq_pages, plan.nwork,
                plan.col_rows.astype(I32), plan.fold_src.astype(I32)]
    if has_tab:
        smem_ops.append(jnp.asarray(ar_tab, I32))
    if dyn_base:
        smem_ops.append(jnp.asarray(base, I32).reshape(1))
    n_sp = len(smem_ops)
    partner, factors = (jnp.asarray(m, BF16) for m in qnr._rope_matrices(d, g.rotary))
    mask = jnp.ones((t, 1), F32) if valid is None else (jnp.arange(t)[:, None] < valid).astype(F32)
    staged = [qkv0, cos_sin, partner, factors, plan.fold_src.reshape(-1, 1).astype(I32), plan.cand_pos,
              plan.local_page, plan.local_limit, plan.base, res0, mask]
    n_staged = len(staged)
    # EP_NAMES / NXT_NAMES entries may be per-layer lists (entry i = layer base + i, chosen per DMA like the caches;
    # small rows [1, N]): the served per-layer weights read in place instead of stacked copies
    w_lists = {k: list(d[k]) for d in (ep_ops, nxt_ops) for k in d if _listed(d[k])}
    for k, v in w_lists.items():
        assert len(v) == P.layers and k not in ("w13", "s13", "w2", "s2e", "moves"), (k, len(v), P)
    ep_list = [x for k in EP_NAMES for x in (w_lists[k] if k in w_lists else [ep_ops[k]])]
    nxt_list = [x for k in NXT_NAMES for x in (w_lists[k] if k in w_lists else [nxt_ops[k]])]
    n_of = lambda k: len(w_lists[k]) if k in w_lists else 1  # noqa: E731
    caches_flat = [*kv, *idx, *sc] if listed else [kv, idx, sc]
    n_caches = len(caches_flat)
    any_ops = [*staged, plan.table, plan.attn_table, *hbm_caches(caches_flat, alias), qk_tab.astype(F32),
               *(o_w if ow_listed else [o_w]), *(o_s_op if ow_listed else [o_s_op]), *ep_list, *nxt_list]
    cache_at = n_sp + n_staged + 2

    def parent(*refs):
        it = iter(refs)
        take = lambda k: [next(it) for _ in range(k)]  # noqa: E731
        sm = take(n_sp)
        me_s, dr_s = sm[:2]
        runs_s = sm[2:7]
        work_s, tinfo_s, spages_s, nwork_s, col_s, src_s = sm[7:13]
        tab_s = sm[13] if has_tab else None
        B = sm[-1][0] if dyn_base else P.base  # the call's first layer
        staged_h = take(n_staged)
        itab, atab = take(2)
        cache_in = take(n_caches)
        (qt_h,) = take(1)
        ow_h, os_h = take(n_ow), take(n_ow)
        if not ow_listed:
            ow_h, os_h = ow_h[0], os_h[0]
        e = {k: (take(n_of(k)) if k in w_lists else take(1)[0]) for k in EP_NAMES}
        nx = {k: (take(n_of(k)) if k in w_lists else take(1)[0]) for k in NXT_NAMES}
        qkv_out, res_out = take(2)
        cache_r = take(n_caches) if alias else cache_in
        kv_r0, idx_r0, sc_r0 = cache_r[:n_kv], cache_r[n_kv:2 * n_kv], cache_r[2 * n_kv:]
        if not listed:
            kv_r0, idx_r0, sc_r0 = kv_r0[0], idx_r0[0], sc_r0[0]
        aux_out = take(1)[0] if aux_rows else None
        (aparts_v,) = take(1)  # the stage's attention out (a VMEM output: the served body's aligned 8-row stores)
        # scratch
        staged_v = take(n_staged)
        (qkv_v, cs_v, pa_v, fa_v, src_v, cpos_v, lp_v, ll_v, base_v, res_a, mask_v) = staged_v
        (ssem, psem, gsend, grecv, bar, osem) = take(6)
        asem = take(1)[0] if aux_rows else None
        res_b, qt_v, had_v = take(3)
        ow_v, os_v = (None, None) if ow_scoped else take(2)
        pers_att = take(len(persist_att))  # nobar: kg / vg / iqg + the stage's peer-written scratch
        stage_bufs = take(len(stage_scr))
        att_bufs = None if att_scoped else take(len(att_vmem))
        axis.me_ref = me_s
        hmat = _hadamard(d)
        res_c = (res_a, res_b)

        # ---- once per call: staged operands ----
        cps = [pltpu.make_async_copy(h, v, ssem.at[i]) for i, (h, v) in enumerate(zip(staged_h, staged_v))]
        for c in cps:
            c.start()

        def ow_copy(lay, ow_d=None, os_d=None):
            """[o_w, o_s, qk_tab] row copies of layer lay (ow_scoped: o_w / o_s into the attention scope's ow_d /
            os_d; None entries when those are not given)."""
            ow_d = ow_v if ow_d is None else ow_d
            os_d = os_v if os_d is None else os_d
            if ow_listed:
                ow_src = refswitch.SwitchRef(ow_h, lay - B)
                os_src = refswitch.SwitchRef(os_h, lay - B)
            else:
                ow_src, os_src = ow_h.at[P.row("o_w", lay)], os_h.at[P.row("o_s", lay)]
            if ow_blocks:
                ow_src = ow_src.at[0]
            return [None if ow_d is None else pltpu.make_async_copy(ow_src, ow_d, psem.at[0]),
                    None if os_d is None else pltpu.make_async_copy(os_src, os_d, psem.at[1]),
                    pltpu.make_async_copy(qt_h.at[P.row("qkt", lay)], qt_v, psem.at[2])]

        for c in ow_copy(B):
            if c is not None:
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
            kr = (lay - B) if listed else P.row("kv", lay)
            if negctl and j == 1:  # deliberate mutation (negative control): layer base + 1 reads layer base's rows
                kr = jnp.where(lay == B + 1, kr - 1, kr)
            if listed:  # the layer's own arrays, chosen per DMA
                kv_r, idx_r = refswitch.SwitchRef(kv_r0, kr), refswitch.SwitchRef(idx_r0, kr)
                sc_r = refswitch.SwitchRef(sc_r0, kr // P.sc_share)
            else:
                kv_r, idx_r, sc_r = kv_r0.at[kr], idx_r0.at[kr], sc_r0.at[kr // P.sc_share]
            pf = ow_copy(lay)
            pf[2].wait()  # qk_tab (started one layer ahead)
            xa_r = res_c[1 - j % 2] if share_xa else xa_v_p[0]

            def next_ow():
                @pl.when(lay + 1 < B + P.layers)
                def _():
                    for c in ow_copy(lay + 1):
                        if c is not None:
                            c.start()

            def attn_phase(*bufs):
                bufs = list(bufs)
                if ow_scoped:  # this layer's o_w / o_s, under the attention stages
                    ow_l, os_l = bufs[-2:]
                    bufs = bufs[:-2]
                    pfl = ow_copy(lay, ow_l, os_l)[:2]
                    for c in pfl:
                        c.start()
                else:
                    ow_l, os_l, pfl = ow_v, os_v, pf[:2]
                if nobar:  # the gather's landing buffers and the stage's peer-written scratch persist
                    bufs = bufs[:5] + list(pers_att[:3]) + bufs[5:]
                    held = list(pers_att[3:])
                else:
                    held = bufs[14:]  # bar: the stage's peer-written scratch (REMOTE_SCRATCH order)
                (q_v, k_v, v_v, iq_v, ik_v, kg_v, vg_v, iqg_v, kw_v, vw_v, scores_v, cand_v, qrot_v, attn_v) = bufs[:14]
                # 1. qk_norm_rope
                with _sc("mk_w01_rope"):
                    stage.run(rope, [qkv_v, cs_v, qt_v, pa_v, fa_v], [q_v, k_v, v_v, iq_v, ik_v], ())
                sc_g = _sc("mk_w02_gather_qrot")
                sc_g.__enter__()
                # 2. K / V / index q gather over the lane (copies in flight under the q rotation); with pre "bar"
                # this round is also the DCP 4 stage's entry round (its peer-written scratch is `held`, live now)
                if not nobar:
                    dcp4_layer.lane_barrier(bar.at[0], dr_s[0], axis, dcp, interpret)
                gather_wait = dcp4_layer.kv_gather(dr_s, (k_v, v_v, iq_v), (kg_v, vg_v, iqg_v), gsend, grecv, axis,
                                                   dcp=dcp, reps=g.reps, interpret=interpret)
                # 8. q rotation (under the gather)
                for i in range(hl):
                    qrot_v[i] = rotate_stage.rotate_rows(q_v[i], hmat)
                if "q" in pre:  # the stage's query-head copies, now (they land under the write / indexer)
                    q_all_h, ssem_h, rsem_h = held[0], held[2], held[3]
                    dcp4_stage.start_q(dr_s[0], qrot_v, q_all_h, ssem_h, rsem_h, axis=axis, dcp=dcp,
                                       interpret=interpret, local=stage_local)
                gather_wait()
                sc_g.__exit__(None, None, None)
                # 3. fp4 KV / index write (write-through)
                with _sc("mk_w03_write"):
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
                with _sc("mk_w06_indexer"):
                    pl.run_scoped(idx_region, qrows_shape, idx_out, *idx_scratch)

                # 7. slot candidates, then the packed [T, G 2 topk]
                def cand_region(packed_v):
                    stage.run(cp["kern"], [cpos_v, scores_v], [packed_v], cp["scratch"], lead=(dr_s,))
                    for hh in range(gh):
                        cand_v[:, hh * 2 * topk:(hh + 1) * 2 * topk] = packed_v[pl.ds(hh * t, t), :]
                with _sc("mk_w08_candidates"):
                    pl.run_scoped(cand_region, pltpu.VMEM((nrows, 2 * topk), F32))

                # 9. the DCP 4 stage
                kern = functools.partial(sp.kern, barrier_sem=bar.at[1])

                def stage_region(lse_v, bufs=None):
                    stage.run(kern, [qrot_v, cand_v, lp_v, ll_v, base_v, atab, kv_r, sc_r, had_v],
                              [attn_v, aparts_v, lse_v], stage_scratch(sp, held), lead=(dr_s,), bufs=bufs)
                with _sc("mk_w12_stage"):
                    if interpret:
                        stage_region(stage_bufs[0], stage_bufs[1:])
                    else:
                        pl.run_scoped(stage_region, lse_shape)
                # 10. o_proj (o_w / o_s started one layer ahead), then the next layer's DMAs (under the MoE block)
                with _sc("mk_w13_oproj"):
                    pfl[0].wait()
                    pfl[1].wait()
                    if oform == "split_bf16":
                        xa_r[...] = oproj_stage.oproj_split(attn_v[...], ow_l[...], os_l[...], scale="pow2")
                    else:
                        e4m3_dot._widen_kernel(attn_v, ow_l, _Row(os_l), xa_r)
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
                def W(dct, k):  # the layer's ref: a stack row, or the layer's own array (per-layer list)
                    if k in w_lists:
                        return refswitch.SwitchRef(dct[k], lay - B)
                    return dct[k].at[R(k)]
                hb = [None, None, W(e, "nw"), W(e, "bias"), None, W(e, "s1"), W(e, "s2"), W(e, "gate"), W(e, "w1s"),
                      W(e, "w2s"), None, None, W(nx, "nw2"), W(nx, "wq"), W(nx, "sq")]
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
            for k, row in enumerate(aux_rows):  # the served aux hidden state after this layer (qkvn: the residual)
                @pl.when(lay == row)
                def _(k=k):
                    c = pltpu.make_async_copy(res_c[1 - j % 2], aux_out.at[k], asem.at[0])
                    c.start()
                    c.wait()

        xa_v_p = take(1) if not share_xa else None

        def period_body(p, carry):
            for j in range(P.nl):
                layer(B + p * P.nl + j, j)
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
            pltpu.SemaphoreType.DMA((2,))] + ([pltpu.SemaphoreType.DMA((1,))] if aux_rows else [])
    ow_shapes = [pltpu.VMEM(ow2, ow1.dtype),  # o_w (one layer)
                 pltpu.VMEM(tuple(os1.shape), os1.dtype)]
    persist = [pltpu.VMEM((t, g.h), BF16),                     # residual ping-pong (b)
               pltpu.VMEM(tuple(qk_tab.shape[1:]), F32),       # qk_tab of the layer
               pltpu.VMEM((d, d), BF16)]                       # hadamard (the stage's unrotation)
    persist += [] if ow_scoped else ow_shapes
    att_vmem = [pltpu.VMEM((hl, t, d), BF16),                  # q
                *[pltpu.VMEM((t, d), BF16)] * 4,               # k, v, iq, ik
                *[pltpu.VMEM((gh, t, d), BF16)] * 3,           # gathered k, v, index q
                *[pltpu.VMEM((t, gh * d), BF16)] * 2,          # the write's k / v rows [T, G D]
                pltpu.VMEM((nrows, width), F32),               # gathered scores
                pltpu.VMEM((t, gh * 2 * topk), F32),           # packed candidates
                pltpu.VMEM((hl, t, d), BF16),                  # rotated q
                pltpu.VMEM((t, hl * d), BF16)]                 # attention out
    persist_att = []
    if nobar:  # kg / vg / iqg and the stage's peer-written scratch for the whole call
        persist_att = att_vmem[5:8] + hoist_shapes
        att_vmem = att_vmem[:5] + att_vmem[8:]
    else:
        att_vmem += hoist_shapes  # bar: the stage's peer-written scratch (attention phase, before the lane round)
    if ow_scoped:
        att_vmem += ow_shapes
    lse_shape = pltpu.VMEM(tuple(sp0.out_shape[2].shape), sp0.out_shape[2].dtype)
    stage_scr = ([lse_shape, *stage.shapes([], [], stage_scratch(sp0, [None] * len(hoist)))] if interpret else [])
    xa_scr = [] if share_xa else [pltpu.VMEM((t, g.h), BF16)]
    scratch = staged_scratch + sems + persist + persist_att + stage_scr + ([] if att_scoped else att_vmem) + xa_scr

    # VMEM: persistent + max(attention scope + its largest inner scope, Kernel A scope)
    idx_bytes = indexer_loop.scratch_shapes(idx1.shape, idx1.dtype, plan.table.shape, plan.table.dtype,
                                            block_q=plan.block_q, pages_per_step=plan.pages_per_step,
                                            slots=plan.idx_slots, defer=v3["defer"])[1] + _bytes([idx_out, qrows_shape])
    persist_bytes = (_bytes(staged) + _bytes(persist) + _bytes(persist_att) + _bytes(xa_scr)
                     + _bytes([sp0.out_shape[1]]))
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
              f"borrow {borrow} share_xa {share_xa} oform {oform} pre {'+'.join(sorted(wpre)) or '-'} "
              f"ow_scoped {ow_scoped}", flush=True)

    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    t_out = [jax.ShapeDtypeStruct((t, nq), BF16), jax.ShapeDtypeStruct((t, g.h), BF16)]
    if alias:
        t_out += [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in caches_flat]
    if aux_rows:
        t_out.append(jax.ShapeDtypeStruct((len(aux_rows), t, g.h), BF16))
    t_out.append(sp0.out_shape[1])
    call = pl.pallas_call(
        parent,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=n_sp, grid=(1,), in_specs=[anyspec] * len(any_ops),
            out_specs=[anyspec] * (len(t_out) - 1) + [pl.BlockSpec(memory_space=pltpu.VMEM)],
            scratch_shapes=scratch),
        out_shape=t_out,
        input_output_aliases={cache_at + i: 2 + i for i in range(n_caches)} if alias else {},
        compiler_params=pltpu.CompilerParams(collective_id=None if interpret else parts.collective_id,
                                             vmem_limit_bytes=vmem, disable_bounds_checks=True,
                                             disable_semaphore_checks=True),
        interpret=True if interpret else False,
        name=f"mkb_ws_dcp4-t{t}-l{P.layers}-nl{P.nl}",
    )
    with refswitch.patched():
        res = call(*smem_ops, *any_ops)
    if alias:
        outc = list(res[2:2 + n_caches])
        caches = ([outc[:n_kv], outc[n_kv:2 * n_kv], outc[2 * n_kv:]] if listed else outc)
    else:
        caches = [kv, idx, sc]
    aux = (res[2 + (n_caches if alias else 0)],) if aux_rows else ()
    return (res[0], res[1], *caches, *aux)


def ep_stage_dcp4(t, *, n, h, f, e, is2, num_experts, local, nq, gate_dtype, sw_dtype, scale_pairs, rank_axis="x",
                  chunk=1536, slots=3, ar=None, interpret=False, scope=None, row_chunk=None, ka_scope=None,
                  qkvn_form=None, qkvn_late=True, groups=None, num_moves=0, refine=0, routed_scale=2.0,
                  eps=1e-6, max_bucket=None):
    """The EpMoe of ws_dcp4_call: dcp4_layer.ep_tail's stage (skip_padded) with Kernel A's phase layout minus "o"
    (ka_scope_ws). Default no redundant experts (groups = local, num_moves 0); served rx2: groups = local + slots,
    num_moves / refine of the layer's replica-moves table (ep_layer.ep_stage: one routed row chunk). max_bucket: the
    routed stream's largest row bucket (EpGeom.max_bucket; None = the plan's cap), same bits."""
    if qkvn_form is None:
        qkvn_form = ep_layer.serving_qkvn_form(t, nq, h)
    form = None if ar in (None, "flat") else (ar[5:] if ar.startswith("hier_") else ar)
    return ep_layer.ep_stage(n=n, t=t, h=h, f=f, e=e, is2=is2, num_experts=num_experts, local=local,
                             groups=local if groups is None else groups, num_moves=num_moves, rank_axis=rank_axis,
                             topk=4, routed_scale=routed_scale, eps=eps, chunk=chunk, slots=slots,
                             gate_dtype=gate_dtype,
                             sw_dtype=sw_dtype, nq=nq, qkvn_eps=1e-6, scale_pairs=scale_pairs, refine=refine,
                             skip_padded=True, hier=form, interpret=interpret, scope=scope, qkvn_late=qkvn_late,
                             row_chunk=row_chunk, max_bucket=max_bucket,
                             ka_scope="+".join(sorted(ka_scope_ws(ka_scope, t))), qkvn_form=qkvn_form)
