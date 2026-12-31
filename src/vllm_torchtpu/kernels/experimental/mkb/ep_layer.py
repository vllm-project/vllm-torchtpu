# SPDX-License-Identifier: Apache-2.0
"""MKB WS5: the post-attention MoE block of one EP decode layer (MiniMax-M3 layers 31-59) in one call per TP rank.

Kernel A's body (kernels/experimental/mega_moe) through stage.run with step 5 replaced (mega_moe routed= hook) by
the EP routed experts of mkb/ep_routed: AR1 of the o_proj partial -> residual add + Gemma RMSNorm -> router (f32,
the EP layers' f32 gate) -> shared expert (this rank's TP slice) -> EP routed experts (replica moves, route prep,
one-hot gather, gmm_decode_stream, masked combine; this rank's 20 slots) -> bf16(shared + routed) -> AR2.

Numerics: AR1 / AR2, the residual, the top-k rule and the routed experts are the served bits; the RMSNorm mean, the
router / shared matmuls and the shared activation chain are Kernel A's (not the served XLA EP composition's), so
the EP segment runs behind its own flag + GSM (DESIGN.md).

Operands: the EP expert weights are [L, ...] stacks read at the layer scalar l0 (SMEM) in place; the router, bias,
norm and shared-expert weights are this layer's own (XLA-consumed elsewhere, so per-layer operands).
"""

import dataclasses
import functools
import os

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk
from vllm_torchtpu.kernels.experimental.mkb import ep_routed as epr
from vllm_torchtpu.kernels.experimental.mkb import stage

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32


def _routed_placeholder(*_):  # the _build cache key for "routed on"; the parent binds the real hook
    raise AssertionError("ep_layer binds the routed hook at trace time")


@dataclasses.dataclass(frozen=True)
class EpMoe:
    """The EP MoE stage of a parent kernel: Kernel A parts with routed on (ka_parts) + the routed experts' geometry
    and gmm_decode_stream parts. layers_call(moe=EpMoe) runs it in place of the KA stage."""
    ka_parts: object
    geom: epr.EpGeom
    sparts: dict = dataclasses.field(hash=False, compare=False)
    rank_axis: str = "x"
    # MoE-stack row of EP-layer row 0 (the [57, ...] expert stacks vs the [n_ep, ...] EP copies); from the layout
    # (WS6 mkb_layout.stats()["ep_moe_offset"]: depends on TPU_MOE_TP_DENSE_FP4_LAYERS), never hard-coded.
    moe_offset: int = 0
    # Kernel A's all-reduces: None = the flat protocol; "full" / "ag" = tp_all_reduce_hier's two-level protocol (the
    # served form at c32 T32 / T48); "rh_bf16@p" / "rh_i8@p" = tp_all_reduce_rh's (c32 T96 / T64, p column parts);
    # its layout table is then the body's tab_ref (lead).
    hier: object = None
    # row chunks: the routed experts run on nchunk token chunks of geom.t tokens each (T = nchunk * geom.t); each
    # chunk streams the expert weights again. Only without redundant experts (num_moves 0: the replica moves count
    # hits over the whole step).
    nchunk: int = 1


def ka_scope_knobs(spec=None, t=None):
    """MKB_KA_SCOPE: Kernel A's VMEM phase layout in the EP block (mega_moe._build ka_scope), same bits for every set
    (default none = the call-lifetime layout). "<T>=<knobs>;*=<knobs>" or one set for all T; knobs "+"-joined:
      o   the o_proj partial / residual operands stay in HBM: the partial lands in a phase-A scope buffer (barrier,
          AR1, norm, router), the residual in the residual output buffer (the add runs in place). ep_moe only (a
          parent holding them in VMEM, e.g. ws_period, refuses it).
      a   AR1's landing buffers (receive slots, reduced chunk, result, hier / RH blocks) and the routing table in the
          phase-A scope, freed before the routed experts. Needs Kernel A's own entry barrier (no BARRIER_SKIP).
      y   (qkvn) the second all-reduce's result in the normed rows' buffer (dead after the routed step).
    "1" / "all" = o+a+y."""
    raw = os.environ.get("MKB_KA_SCOPE", "") if spec is None else spec
    if not isinstance(raw, str):
        raw = "+".join(sorted(raw))
    if "=" in raw:
        table = dict(x.split("=", 1) for x in raw.replace(" ", "").split(";") if x)
        assert all(k == "*" or k.isdigit() for k in table), f"MKB_KA_SCOPE={raw!r}"
        raw = table.get(str(t), table.get("*", "")) if t is not None else table.get("*", "")
    raw = raw.strip()
    if raw in ("1", "all"):
        raw = "o+a+y"
    knobs = frozenset(k.strip() for k in raw.replace("+", ",").split(",") if k.strip())
    assert not knobs - {"o", "a", "y"}, f"MKB_KA_SCOPE={raw!r}"
    return knobs


def gate_borrow_on(sk, t, e, gate_dtype, router_prec="bf16"):
    """Scope k's gate_borrow (mega_moe): the bf16 [E, H] router weight in Kernel A's part + output rows, E <= 2 T."""
    return ("k" in sk and router_prec == "bf16" and jnp.dtype(gate_dtype) == jnp.dtype(BF16) and e % 2 == 0
            and e // 2 <= mk.padded_rows(t))


def router_t_refusals(buckets, e, gate_dtype, scope=None):
    """Buckets whose EP block cannot take Kernel A's router_t: scope k's gate_borrow holds the router weight in
    buffers router_t does not read (MKB_EP_SCOPE when scope is None)."""
    return [f"T{t}: MKB_EP_SCOPE k borrows the router weight's VMEM (gate_borrow), router_t needs its own"
            for t in buckets if gate_borrow_on(epr.scope_knobs(scope, t), t, e, gate_dtype)]


def ep_stage(*, n, t, h, f, e, is2, num_experts, local, groups, num_moves, rank_axis, topk=4, routed_scale=2.0,
             eps=1e-6, act="swigluoai", chunk=1536, slots=3, nq=0, qkvn_eps=1e-6, gate_dtype=F32,
             sw_dtype=jnp.float8_e4m3fn, moe_offset=0, scale_pairs=False, refine=0, skip_padded=False,
             hier=None, interpret=False, router_prec="bf16", qkvn_late=None, scope=None, row_chunk=None,
             ka_scope=None, qkvn_form="ka", max_bucket=None, overlap=None, router_t=None):
    """Build the EP MoE stage (nq > 0: with the next layer's add + norm + qkv in the second all-reduce, qkvn).
    router_prec "bf16" (default): the router dot on bf16 rows x bf16(gate) with f32 accumulation, the bits of the
    served EP router (GateLinear F.linear(x.float(), W_f32) at torch_tpu's default precision = one bf16 pass;
    p0_ep_numerics.md: logits within ~1e-7, 0 top-k flips in 98K rows). "f32" (HIGHEST) is more exact than served
    and flips near-tie picks (0.6-0.8% of tokens per layer).
    hier: Kernel A's AR form (EpMoe.hier): None (flat), "full" / "ag" (two-level), "rh_bf16" / "rh_i8" / "rh_i8rs"
    with an optional "@parts" (default 2; tp_all_reduce_rh; int8 modes on T % 64 != 0 run bf16, as served).
    scope: the routed region's VMEM layout knobs (ep_routed.scope_knobs spec for this T; None = MKB_EP_SCOPE), same
    bits for every set. row_chunk: the routed experts' token chunk (None / >= t: one chunk = the old block; else T a
    multiple of it, num_moves 0; per token the same bits, the weights stream once per chunk).
    ka_scope: Kernel A's phase layout (ka_scope_knobs spec for this T; None = MKB_KA_SCOPE), same bits.
    qkvn_form (nq > 0): the next layer's norm + qkv arithmetic, mega_moe QKVN_FORMS: "ka" Kernel A's own,
    "split_bf16" / "widen" the served c48 / c56 decode forms (serving_qkvn_form gives the bucket's).
    num_moves 0: no redundant experts (no replica-moves table; the logical ids are the slots, groups == local).
    max_bucket: the routed stream's largest entry bucket (EpGeom.max_bucket). overlap: the routed hook's
    ep_routed.overlap_knobs spec (None = MKB_EP_OVERLAP), for the stream knob c builds. router_t: Kernel A's
    router_t (mega_moe._router_t, same bits; not with scope k's gate_borrow)."""
    assert router_prec in ("bf16", "f32"), router_prec
    assert hier is None or hier in ("full", "ag") or mk.rh_form(hier), hier  # the parent passes ar_tab
    mp = mk.padded_rows(t)
    assert mp == t, "EP MoE stage: T a multiple of the row alignment"
    if mk.rh_form(hier) is not None:
        hier = mk.rh_normalize(hier, mp, h, n)
    sk = epr.scope_knobs(scope, t)
    if epr.scope_chunk(sk, None) is not None:  # scope c<N>
        chunk = epr.scope_chunk(sk, chunk)
        assert h % chunk == 0 and f % chunk == 0, ("stream chunk rows divide H and F", chunk, h, f)
    tc = t if row_chunk is None or int(row_chunk) >= t else int(row_chunk)
    assert tc == t or (t % tc == 0 and tc % 16 == 0), ("row_chunk: a multiple of 16 dividing T", t, tc)
    assert tc == t or num_moves == 0, "row_chunk < T: replica moves count hits over the whole step (num_moves 0 only)"
    assert num_moves or (groups == local and not refine), "num_moves 0: groups == local, refine 0"
    geom = epr.EpGeom(t=tc, topk=topk, h=h, f=f, num_experts=num_experts, ep=n, local=local, groups=groups,
                      num_moves=num_moves, chunk=chunk, slots=slots, scale_pairs=bool(scale_pairs),
                      refine=int(refine), skip_padded=bool(skip_padded),
                      scope=frozenset(k for k in sk if k[0] != "c"), max_bucket=max_bucket,
                      col_passes=epr.COL_PASSES if "c" in epr.overlap_knobs(overlap, tc) else 1,
                      in_place="r" in epr.overlap_knobs(overlap, tc))
    sparts = epr.stream_parts(geom, interpret)
    # scope k: the router weight in Kernel A's part + output rows (mega_moe gate_borrow); needs the bf16 gate copy
    # (router_prec bf16 reads bf16(gate) either way: same bits) and E <= 2 T; otherwise k is a no-op
    gate_borrow = gate_borrow_on(sk, t, e, gate_dtype, router_prec)
    # MKB_KA_PROBE: localization only, Kernel A's timing probes (mega_moe.kernel.PROBES, e.g. ar_local / shared_off_t)
    # rows / srows / f2 / slots describe the (unused) TP-dense records: any consistent values.
    fs = h // 2
    parts = mk._build(n, mp, h, e, topk, int(is2), h + fs, 8, 2 * fs, 2, float(eps), float(routed_scale), True,
                      router_prec, False, False, None, act, jnp.dtype(gate_dtype), jnp.dtype(jnp.float4_e2m1fn),
                      jnp.dtype(sw_dtype), bool(interpret), os.environ.get("MKB_KA_PROBE") or None, hier, 1, True, 0, False, None, 1, rank_axis,
                      frozenset(), False, "entry", int(nq), float(qkvn_eps), parts=True, routed=_routed_placeholder,
                      qkvn_late=bool(nq) and (os.environ.get("MKB_QKVN_LATE", "") == "1" if qkvn_late is None
                                              else bool(qkvn_late)),
                      gate_borrow=gate_borrow, ka_scope=ka_scope_knobs(ka_scope, t),
                      qkvn_form=qkvn_form if nq else "ka", router_t=router_t)
    return EpMoe(ka_parts=parts, geom=geom, sparts=sparts, rank_axis=rank_axis, moe_offset=int(moe_offset),
                 hier=hier, nchunk=t // tc)


def serving_qkvn_form(t, nq=1536, h=6144):
    """The served qkv_proj path at a decode bucket of T rows under the current env, as a mega_moe qkvn form:
    "split_bf16" (FP8_SPLIT window with FP8_SPLIT_BF16), "widen" (the FP8_WIDEN_LINEARS qkv_proj plan's bucket:
    e4m3_dot.widen_norm_matmul), else NotImplementedError (the other served paths are not mirrored)."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.kernels.experimental.mkb import oproj_stage
    from vllm_torchtpu.models.minimax_m3.kernels import e4m3_dot
    if max(1, envs.TPU_MINIMAX_M3_FP8_SPLIT_MIN_ROWS) <= t <= envs.TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS:
        if envs.TPU_MINIMAX_M3_FP8_SPLIT_BF16 and not envs.TPU_MINIMAX_M3_FP8_SPLIT_QKV_VMEM:
            return "split_bf16"
        raise NotImplementedError(f"served qkv at T{t}: split-e4m3 without FP8_SPLIT_BF16 / with QKV_VMEM")
    if (oproj_stage._listed(envs.TPU_MINIMAX_M3_FP8_WIDEN_LINEARS, t, "model.layers.0.self_attn.qkv_proj")
            and e4m3_dot.widen_norm_matmul_applies(t, h, nq)):
        return "widen"
    raise NotImplementedError(f"served qkv at T{t} is neither split_bf16 nor widen_norm")


def _pscope(ep: EpMoe, ovl):
    """Scope p in effect: the stream's buffers in routed()'s own scope (not with the speculative prefetch e / s, whose
    copies need the ring before that scope would open)."""
    return "p" in ep.geom.scope and not ({"e", "s"} & set(ovl or ()))


def _ring_standins(ep: EpMoe):
    """The stream scratch with its weight ring (ep_routed.RING_AT) as small stand-ins (the parent's ring is used)."""
    sh = list(ep.sparts["scratch"])
    for i in epr.RING_AT:
        x = sh[i]
        sh[i] = pltpu.SemaphoreType.DMA((1, 2)) if i == 8 else pltpu.VMEM((1, 8, 128), x.dtype)
    return sh


def ring_shapes(ep: EpMoe):
    """The stream's weight ring (w slots, scale slots, DMA semaphores) a parent opens around Kernel A for knob s."""
    return [ep.sparts["scratch"][i] for i in epr.RING_AT]


def hook_scratch_shapes(ep: EpMoe, ovl=None, ring=False):
    """The routed hook region's buffers (routed_hook(scratch=...) takes them from the parent instead of
    pl.run_scoped). ovl: the region's overlap knobs (scope r + knob d: the routed-out buffer is a stand-in).
    ring: the parent holds the stream's weight ring (knob s): stand-ins in its place."""
    g = ep.geom
    no_rout = "r" in g.scope and ovl is not None and "d" in ovl
    return [pltpu.VMEM((g.rows, 1), I32), pltpu.VMEM((g.rows, 1), F32), pltpu.SMEM((1,), I32),
            pltpu.SMEM((max(2 * g.num_moves, 2),), I32), pltpu.SemaphoreType.DMA((1,)),
            pltpu.VMEM((16, 128) if no_rout else (g.t, g.h), BF16), *epr.scratch_shapes(g, ep.sparts),
            *(() if _pscope(ep, ovl) else _ring_standins(ep) if ring else ep.sparts["scratch"])]


# index of the routed experts' gathered-rows buffer (stream lhs, ep_routed.scratch_shapes[13]) in the hook region
_X_AT = 6 + 13


def routed_hook(ep: EpMoe, w13, s13, w2, s2, mv_hbm, scratch=None, x_buf=None, ovl=None, ring=None):
    """The routed= callable for Kernel A's step 5, on this layer's EP weights (HBM refs, e.g. stack.at[l]) and its
    replica-moves table (HBM / ANY ref [2 * num_moves] i32, copied to SMEM). x_buf: a parent VMEM ref (bf16
    [rows16, H]) dead by then, used as the gathered-rows buffer instead of a scoped one (c32 Tier B at T96: the
    attention's o_proj weight buffer). ovl: ep_routed.overlap_knobs spec (None = MKB_EP_OVERLAP). ring: (w, s, sem,
    k) = the stream's weight ring held by the parent (ring_shapes) whose first k chunks of slot 0 the parent already
    started (ep_routed.spec_start, knob s)."""
    g = ep.geom
    t = g.t
    own = epr.scratch_shapes(g, ep.sparts)
    n_own = len(own)

    probe = os.environ.get("MKB_EP_PROBE", "")  # localization only: "routed_off" skips the routed experts
    ovl = epr.overlap_knobs(ovl, t)

    def hook(ids_col, w_col, xn_v, part, shared=None, on_pass=None, first_block=None):
        if probe == "routed_off":
            if shared is not None:
                shared()
            return
        pre, under = None, ()
        if shared is not None:  # Kernel A hands the shared expert over (hook.takes_shared)
            if "b" in ovl:
                under = (shared,)
            elif "b2" in ovl:
                under = (functools.partial(shared, "gu"), functools.partial(shared, "down"))
            else:  # a: under the stream's first weight DMAs; h: right after the hit counts
                pre = shared

        def region(ids_v, w_v, start_s, mv_s, msem, rout_v, *scr):
            if g.num_moves:
                c = pltpu.make_async_copy(mv_hbm, mv_s, msem.at[0])
                c.start()
            start_s[0] = lax.axis_index(ep.rank_axis) * g.groups
            if g.num_moves:
                c.wait()
            sscope = _pscope(ep, ovl) and scratch is None  # scope p: routed() opens the stream's scope
            sscr = None if sscope else list(scr[n_own:])
            if ring is not None:  # knob s: the parent's ring in place of the stand-ins
                for i, r in zip(epr.RING_AT, ring[:3]):
                    sscr[i] = r
            for k in range(ep.nchunk):  # row chunks (one = the old block)
                ids_v[...] = ids_col[k * g.rows:(k + 1) * g.rows]
                w_v[...] = w_col[k * g.rows:(k + 1) * g.rows]
                rows_k = pl.ds(k * t, t)
                # served: shared_output + routed, one bf16 add (vLLM moe_runner); knob d adds in the combine itself
                add_to = part.at[rows_k] if "d" in ovl else None
                epr.routed(ids_v, w_v, xn_v.at[rows_k], mv_s, start_s, w13, s13, w2, s2, rout_v, scr[:n_own],
                           sscr, g=g, skern=ep.sparts["kern"], ovl=ovl if k == 0 else ovl - {"e", "s"},
                           pre=pre if k == 0 else None, under=under if k == 0 else (), add_to=add_to,
                           sshapes=ep.sparts["scratch"] if sscope else None,
                           spec=ring[3] if ring is not None and k == 0 else 0,
                           on_pass=on_pass if k == 0 else None,
                           first_block=first_block if k == 0 else None)
                if add_to is None:
                    part[rows_k, :] = (part[rows_k, :].astype(F32) + rout_v[...].astype(F32)).astype(BF16)
        if scratch is not None:  # the parent's (persistent) buffers (hook_scratch_shapes without scope p)
            region(*scratch)
        elif x_buf is not None:
            shapes = hook_scratch_shapes(ep, ovl, ring is not None)
            want = shapes.pop(_X_AT)
            assert tuple(x_buf.shape) == tuple(want.shape) and x_buf.dtype == want.dtype, (x_buf.shape, want.shape)
            pl.run_scoped(lambda *r: region(*r[:_X_AT], x_buf, *r[_X_AT:]), *shapes)
        else:
            pl.run_scoped(region, *hook_scratch_shapes(ep, ovl, ring is not None))
    hook.takes_shared = bool(ovl & {"a", "b", "b2", "h"})
    # knob c: Kernel A all-reduces the stream's output column passes as they finish (hook(on_pass=))
    hook.col_passes = epr.COL_PASSES if "c" in ovl and probe not in ("routed_off", "no_stream") else 1
    return hook


def _parent(l0_s, *refs, ep, qkvn, ovl=frozenset()):
    tab_s = None
    if ep.hier:
        tab_s, *refs = refs
    (xa, res0, nw, bias, mask, s1, s2, gw, w1s, w2s, w13, s13, w2, s2e, mv), refs = refs[:15], refs[15:]
    nxt, (out, resout) = (refs[:3], refs[3:]) if qkvn else ((), refs)
    parts = ep.ka_parts
    hbm_kind = [s is not None and getattr(s, "memory_space", None) in (pltpu.HBM, pl.ANY) for s in parts.in_specs]
    l0 = l0_s[0]

    def ka(ring=None):
        hook = routed_hook(ep, w13.at[l0], s13.at[l0], w2.at[l0], s2e.at[l0], mv.at[l0], ovl=ovl, ring=ring)
        kern = functools.partial(parts.kern, routed=hook)
        ops = [xa, res0, nw, bias, mask, s1, s2, gw, w1s, w2s, None, None, *nxt]
        ops = [o if (o is None or hbm_kind[i]) else stage.ToVmem(o) for i, o in enumerate(ops)]
        stage.run(kern, ops, [stage.ToVmem(out), stage.ToVmem(resout)], parts.scratch, lead=(None, tab_s))

    if "s" in ovl and epr.spec_chunks(ep.geom):
        # knob s: the stream's weight ring opens before Kernel A; slot 0's first chunks go out now, under Kernel A's
        # entry (copy-ins, barrier, AR1, norm, router) and the routed region's moves / route prep
        def with_ring(w, s, sem):
            k = epr.spec_start(ep.geom, w13.at[l0], s13.at[l0], w, s, sem)
            ka((w, s, sem, k))
        pl.run_scoped(with_ring, *ring_shapes(ep))
    else:
        ka()


def ep_moe(xa, residual, norm_w, gate_w, bias, sh_w1, sh_s1, sh_w2, sh_s2, w13, s13, w2, s2, moves, layer, *,
           n, rank_axis, num_experts, local, groups, topk=4, routed_scale=2.0, eps=1e-6, act="swigluoai",
           chunk=1536, slots=3, qkv_next=None, refine=0, skip_padded=False, valid=None, hier_tab=None,
           hier_mode="full", ar=None, ar_tab=None, interpret=False, overlap=None, vmem_mib=None, qkvn_eps=1e-6,
           scope=None, qkvn_late=None, row_chunk=None, ka_scope=None, qkvn_form="ka", router_t=None):
    """Per rank under shard_map over the 1-D TP mesh. xa [T, H] bf16 (o_proj partial), residual [T, H] bf16;
    norm_w [H], gate_w [E, H] f32, bias [E] f32; shared expert TP slice sh_w1 [H, 2 Is] e4m3, sh_s1 [2 Is],
    sh_w2 [Is, H] e4m3, sh_s2 [H]; EP expert stacks w13 [L, G, H, 2F] fp4, s13 [L, G, H/128, 1, 2F] f32,
    w2 [L, G, F, H] fp4, s2 [L, G, F/128, 1, H] f32; moves [L, 2 * num_moves] i32 (or [2 * num_moves]: one layer);
    layer i32 (traced ok). Returns (all-reduced bf16(shared + routed) [T, H], new residual [T, H]); with
    qkv_next = (nw2 [H], wq [H, Nq] e4m3, sq [Nq]) Kernel A's qkvn: (next layer's qkv [T, Nq], next residual).
    overlap: the routed region's schedule knobs (ep_routed.overlap_knobs spec; None = MKB_EP_OVERLAP), same bits.
    scope: the VMEM layout knobs (ep_routed.scope_knobs spec; None = MKB_EP_SCOPE), same bits. qkvn_late: Kernel A's
    qkvn weight in a scope after the routed experts (None = MKB_QKVN_LATE), same bits. moves None: no redundant
    experts (groups == local). row_chunk: ep_stage's (the routed experts on T / row_chunk token chunks).
    ka_scope: Kernel A's VMEM phase layout (ka_scope_knobs spec; None = MKB_KA_SCOPE), same bits.
    vmem_mib: the op's vmem limit in MiB (None = MKB_EP_VMEM_MIB per T, else used + 16 MiB capped at 63): a tighter
    limit leaves XLA room to keep prefetches (e.g. the next layer's qkv weight) in flight across the op; same bits.
    AR form of both in-kernel all-reduces: hier_tab (tp_all_reduce_hier.layout_table) + hier_mode, or ar = "flat" |
    "hier_full" | "hier_ag" | "rh_bf16" | "rh_i8" | "rh_i8rs" (rh: optional "@parts", default 2) with ar_tab its layout
    table (tp_all_reduce_hier / tp_all_reduce_rh.layout_table). Default: flat."""
    if ar is not None:
        if hier_tab is not None:
            raise ValueError("ep_moe: pass either ar / ar_tab or hier_tab")
        if ar == "flat":
            ar_tab = None
        elif ar_tab is None:
            raise ValueError(f"ep_moe: ar={ar!r} needs ar_tab")
        elif ar.startswith("hier_"):
            hier_tab, hier_mode, ar_tab = ar_tab, ar[5:], None
        elif mk.rh_form(ar) is None:
            raise ValueError(f"ep_moe: unknown ar form {ar!r}")
    form = ar if ar_tab is not None else (hier_mode if hier_tab is not None else None)
    tab = ar_tab if ar_tab is not None else hier_tab
    t, h = xa.shape
    e = gate_w.shape[0]
    if moves is None:  # no redundant experts: num_moves 0 (a [L, 2] stand-in operand, never read)
        moves = jnp.zeros((w13.shape[0], 0), I32)
    if moves.ndim == 1:
        moves = jnp.broadcast_to(moves, (w13.shape[0],) + moves.shape)
    ep = ep_stage(n=n, t=t, h=h, f=w2.shape[2], e=e, is2=sh_w1.shape[1], num_experts=num_experts, local=local,
                  groups=groups, num_moves=moves.shape[1] // 2, rank_axis=rank_axis, topk=topk,
                  routed_scale=routed_scale, eps=eps, act=act, chunk=chunk, slots=slots,
                  gate_dtype=gate_w.dtype, sw_dtype=sh_w1.dtype, nq=0 if qkv_next is None else qkv_next[1].shape[1], qkvn_eps=qkvn_eps,
                  scale_pairs=s13.dtype == I32, refine=refine, skip_padded=skip_padded,
                  hier=form, interpret=interpret, scope=scope, qkvn_late=qkvn_late, row_chunk=row_chunk,
                  ka_scope=ka_scope, qkvn_form=qkvn_form, overlap=overlap, router_t=router_t)
    if moves.shape[1] == 0:
        moves = jnp.zeros((w13.shape[0], 2), I32)
    # valid: rows [valid, T) are padding (Kernel A zeroes their router weights; with skip_padded they take no slot)
    mask = jnp.ones((t, 1), F32) if valid is None else (jnp.arange(t)[:, None] < valid).astype(F32)
    ops = (xa, residual, norm_w.reshape(1, h).astype(F32), bias.reshape(1, e).astype(F32), mask,
           sh_s1.reshape(1, -1).astype(F32), sh_s2.reshape(1, h).astype(F32), gate_w, sh_w1, sh_w2, w13, s13, w2, s2,
           moves.astype(I32))
    nq = h
    if qkv_next is not None:
        nw2, wq, sq = qkv_next
        nq = wq.shape[1]
        ops += (nw2.reshape(1, h).astype(F32), wq, sq.reshape(1, nq).astype(F32))
    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    vmem = ep.ka_parts.vmem_used + ep.sparts["vmem_bytes"] + (16 << 20)
    vmem_cap = 63 << 20
    if vmem_mib is None:  # MKB_EP_VMEM_MIB="<T>:<MiB>,...": the op's vmem limit per T (frees VMEM for XLA's prefetches)
        over = dict(kv.split(":", 1) for kv in os.environ.get("MKB_EP_VMEM_MIB", "").split(",") if kv)
        vmem_mib = float(over[str(t)]) if str(t) in over else None
    if vmem_mib is not None:
        vmem = vmem_cap = int(vmem_mib * (1 << 20))
    return pl.pallas_call(
        functools.partial(_parent, ep=ep, qkvn=qkv_next is not None, ovl=epr.overlap_knobs(overlap, t)), **extra,
        out_shape=(jax.ShapeDtypeStruct((t, nq), BF16), jax.ShapeDtypeStruct((t, h), BF16)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1 + (tab is not None), grid=(1,), in_specs=[anyspec] * len(ops),
            out_specs=(anyspec, anyspec)),
        compiler_params=pltpu.CompilerParams(collective_id=ep.ka_parts.collective_id,
                                             vmem_limit_bytes=min(max(vmem, min(32 << 20, vmem_cap)), vmem_cap)),
        name=f"mkb_ep_moe-t{t}-h{h}-e{e}",
    )(jnp.reshape(layer, (1,)).astype(I32), *(() if tab is None else (jnp.asarray(tab, I32),)), *ops)
