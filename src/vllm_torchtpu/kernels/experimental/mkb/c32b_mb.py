# SPDX-License-Identifier: Apache-2.0
"""c32 Tier B microbench / bitwise cases (mb arms): one c32 decode layer = split attention + o_proj + the EP MoE block.

  mkb_c32_ep      c32_ep_layer.c32_split_ep_layer: one parent call (attention + o_proj + EP MoE block)
  mkb_c32_ep_seq  the same stages as two calls (c32_split_layer, then ep_layer.ep_moe): the bitwise reference of
                  mkb_c32_ep, and the Tier A + separate-EP-call timing
Operands: c32_attn's (c32 env) + one EP layer at the c32 served geometry (144 logical experts, EP 8, 18 native +
2 redundant = 18 slots / rank, bf16-pair expert scales, moves refine 1, skip padded). Outputs: (moe_out after AR2,
residual, caches); moe_out carries into the next call's residual (keeps every stage live in chains).

  mb --arms vllm_torchtpu.kernels.experimental.mkb.c32b_mb:mkb_c32_ep_seq,vllm_torchtpu.kernels.experimental.mkb.c32b_mb:mkb_c32_ep \\
     --pairs mkb_c32_ep_seq:mkb_c32_ep --tokens 32,48,64,96
"""

import dataclasses
import functools
import os

import jax.numpy as jnp
import numpy as np
from jax import lax

from vllm_torchtpu.kernels.experimental.mkb import c32_attn as M  # noqa: I001  (applies the c32 env first)
from vllm_torchtpu.kernels.experimental.mkb.tools import cases as C

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
E32, LOCAL32, G32, F_EP = 128, 16, 18, 3072  # served c32: 128 logical, 16 native + 2 rx2 (route_prep "groups 18")
# MKB_C32B_PRESTAGE: entry (router / shared weights DMA'd from the layer entry) | none (Kernel A issues them).
PRESTAGE = os.environ.get("MKB_C32B_PRESTAGE", "")
# gmm_decode_stream weight slots per T in the one-call layer: T96 with the served 3 is 7.3 MiB over VMEM (AOT);
# 2 slots (a DMA pipeline depth: same bits) fit. MKB_C32B_SLOTS="96:2,64:3" overrides.
SLOTS = {96: 2}
SLOTS.update({int(a): int(b) for a, b in (kv.split(":") for kv in os.environ.get("MKB_C32B_SLOTS", "").split(",") if kv)})
# routed weight-stream chunk (F columns per DMA) per T: MKB_C32B_EPCHUNK="96:1024" (smaller chunk = smaller slots in VMEM)
EPCHUNK = {int(a): int(b) for a, b in (kv.split(":") for kv in os.environ.get("MKB_C32B_EPCHUNK", "").split(",") if kv)}


def moves32(n):
    """A replica-moves table for 18 native + 2 redundant slots: redundant slot j of rank r holds an expert of rank
    (r + 3 + j) % n."""
    from vllm_torchtpu.kernels import moe_replica_assign as rxa
    red = G32 - LOCAL32
    lg, ph = [0] * (n * red), [0] * (n * red)
    for j in range(red):
        for r in range(n):
            lg[r * red + j] = ((r + 3 + j) % n) * LOCAL32 + (r + j) % LOCAL32
            ph[r * red + j] = r * G32 + LOCAL32 + j
    return np.asarray(rxa.moves_table(lg, ph, n, red), np.int32)


def _pairs_init(lo, hi):
    """bf16-pair packed expert scales ([G, K/128, 1, N/2] i32 words) of uniform(lo, hi) bf16 values."""
    def init(key, shape, dtype):
        import jax
        from vllm_torchtpu.kernels.megablox import scale_pairs
        full = shape[:-1] + (2 * shape[-1],)
        return scale_pairs.pack(jax.random.uniform(key, full, F32, lo, hi)).astype(dtype)
    return init


# WS_SERVED_PLACEMENT=1 (default): the EP operands carry the served c32 placement and routing skew, so the per-rank
# imbalance matches serving (offline: max-mean ~1.06 hit slots / rank at T32 with MOVES + refine 1):
#   ep_rx_moves: the served rx2 copies of the layer (moe_placements/minimax_m31_agentx_perm_rx2.json, slot ids under the
#                served expert permutation) as moe_redundant.moves_tensor builds them;
#   bias:        +1 on the slots one real decode step of the c32 AgentX route trace hit at this layer and T bucket
#                (tools/c32_served_routing.json), 0 elsewhere. Bias is selection-only (choice = sigmoid + bias; the
#                weights renormalize the unbiased scores), so the synthetic router routes into that set and the mb sees
#                the trace's per-rank hit counts (steps picked offline so the mb's simulated mean / max-mean match).
# The layer is the served id (cfg.first_layer + l). "0": the old arbitrary moves32 table and normal(0.01) bias.
SERVED = os.environ.get("WS_SERVED_PLACEMENT", "1") == "1"
_RX2 = ("layers", "adapter", "moe_placements", "minimax_m31_agentx_perm_rx2.json")
_ROUTING = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools", "c32_served_routing.json")


@functools.lru_cache(maxsize=None)
def _json(path):
    import json
    with open(path) as f:
        return json.load(f)


def served_moves(layer, n):
    """The served replica-moves table of served layer `layer` (EP8 rx2), or None (no table for this geometry)."""
    import vllm_torchtpu
    from vllm_torchtpu.kernels import moe_replica_assign as rxa
    red = G32 - LOCAL32
    tab = _json(os.path.join(os.path.dirname(os.path.abspath(vllm_torchtpu.__file__)), *_RX2)).get(f"L{layer}")
    if tab is None or n * LOCAL32 != E32 or len(tab["rep"]) != n * red:
        return None
    ph = [r * G32 + LOCAL32 + j for r in range(n) for j in range(red)]  # LayerPlacement.alt_physical
    return np.asarray(rxa.moves_table(tab["rep"], ph, n, red), np.int32)


def served_bias(t, layer):
    """The router bias [E32] f32 of served layer `layer` at T (nearest trace bucket >= T), or None."""
    tab = _json(_ROUTING)
    buckets = sorted(int(k[1:]) for k in tab if k.startswith("T"))
    b = next((x for x in buckets if x >= t), buckets[-1])
    hit = tab[f"T{b}"].get(f"L{layer}")
    if hit is None:
        return None
    out = np.zeros((E32,), np.float32)
    out[np.asarray(hit, np.int64)] = 1.0
    return out


def ep32_operands(cfg, t=None, l=0):
    """One EP layer's operands (layer l of the case: served id cfg.first_layer + l). t: the case's T (the served
    routing bias needs it; None = the old synthetic bias)."""
    h, e, f, g = cfg.h, E32, F_EP, G32
    layer = cfg.first_layer + l
    moves = served_moves(layer, cfg.n) if SERVED else None
    bias = served_bias(t, layer) if SERVED and t is not None and cfg.n * LOCAL32 == E32 else None
    moves = moves32(cfg.n) if moves is None else moves
    ops = [o for o in C.ka_operands(cfg, 0, gate_dtype=F32) if not o.name.startswith(("tw_", "ts_"))]
    ops = [C.Operand(o.name, (e, h), o.dtype, o.sharded, o.init, weight=o.weight) if o.name == "gate_w_00" else
           C.Operand(o.name, (e,), o.dtype, o.sharded, o.init if bias is None else bias, weight=o.weight)
           if o.name == "bias_00" else o
           for o in ops]
    ops += [C.Operand("ep_w13_00", (g, h, 2 * f), C.FP4, True, C.normal(2.0), weight=True),
            C.Operand("ep_s13_00", (g, h // 128, 1, f), I32, True, _pairs_init(0.002, 0.008), weight=True),
            C.Operand("ep_w2_00", (g, f, h), C.FP4, True, C.normal(2.0), weight=True),
            C.Operand("ep_s2_00", (g, f // 128, 1, h // 2), I32, True, _pairs_init(0.002, 0.008), weight=True),
            C.Operand("ep_rx_moves_00", (2 * cfg.n * (g - LOCAL32),), I32, False, moves)]
    return ops


def _ep_args(o):
    return (o["norm_w_00"], o["bias_00"], o["sh_s1_00"], o["sh_s2_00"], o["gate_w_00"], o["sh_w1_00"],
            o["sh_w2_00"], o["ep_w13_00"], o["ep_s13_00"], o["ep_w2_00"], o["ep_s2_00"], o["ep_rx_moves_00"])


def _plan(ops, cfg):
    from vllm_torchtpu.kernels.experimental.mkb import c32_layer, c32_prologue, layer_adapter as la
    sn = C._scale_name(cfg, 0)
    qkv = ops["qkv"]
    t = qkv.shape[0]
    kv, idx, sc = ops["kv_00"], ops["idx_00"], ops[sn]
    sl, bt, cu, dist = ops["seq_lens"], ops["block_tables"], ops["cu_q_lens"], ops["distribution"]
    me = lax.axis_index("x").astype(I32).reshape(1)
    plan = c32_prologue.c32_prologue(sl, bt, cu, dist, ops["hadamard"], num_tokens=t, dcp_rank=C._dcp_rank(),
                                     lane=me // M.DCP, lanes=cfg.n // M.DCP, kv_cache=kv, index_cache=idx,
                                     scale_cache=sc, dcp=M.DCP, topk=M.TOPK, decode_rows=C.ROWS, q_heads=M.HQ)
    s_table = ops["s_table"] if "s_table" in ops else la._s_table(cfg.interpret)
    geom = c32_layer.C32Geom(t=t, h=cfg.h, nq_heads=M.HQ, d=M.D, rotary=ops["cos_sin"].shape[1], nq=qkv.shape[1],
                             n=cfg.n, dcp=M.DCP, topk=M.TOPK, oproj_at=cfg.oproj_at)
    return plan, (sl, bt, cu), me, s_table, geom, (kv, idx, sc)


def mkb_ep_fn(ops, cfg, *, seq=False):
    from vllm_torchtpu.kernels.experimental.mkb import c32_ep_layer, c32_layer, ep_layer
    sn = C._scale_name(cfg, 0)
    plan, meta, me, s_table, geom, (kv, idx, sc) = _plan(ops, cfg)
    alias = cfg.interpret
    attn = (plan, meta, ops["qkv"], ops["cos_sin"], ops["qkt_00"], kv, idx, sc, ops["wo_00"],
            ops["so_00"].reshape(1, -1).astype(F32), s_table, me)
    (nw, bias, s1, s2, gate, w1s, w2s, w13, s13, w2, s2e, mv) = _ep_args(ops)
    valid = ops.get("valid")
    ar, tab = ka_form(ops["qkv"].shape[0], cfg) if os.environ.get("MKB_C32B_TIERB_FORM", "1") == "1" else ("flat", None)
    if seq:
        xa, kv, idx, sc = c32_layer.c32_split_layer(*attn, row0=M._row0(cfg), geom=geom, interpret=cfg.interpret,
                                                    alias_caches=alias)
        mo, res = ep_layer.ep_moe(xa, ops["residual"], nw, gate, bias, w1s, s1, w2s, s2, w13[None], s13[None],
                                  w2[None], s2e[None], mv, jnp.zeros((), I32), n=cfg.n, rank_axis="x",
                                  num_experts=E32, local=LOCAL32, groups=G32, refine=1, skip_padded=True,
                                  slots=SLOTS.get(ops["qkv"].shape[0], 3), valid=valid, ar=ar, ar_tab=tab,
                                  interpret=cfg.interpret)
    else:
        mo, res, kv, idx, sc = c32_ep_layer.c32_split_ep_layer(
            *attn, ops["residual"], nw, bias, s1, s2, gate, w1s, w2s, w13, s13, w2, s2e, mv, row0=M._row0(cfg),
            geom=geom, num_experts=E32, local=LOCAL32, groups=G32, refine=1, skip_padded=True, valid=valid,
            prestage=PRESTAGE or "entry", slots=SLOTS.get(ops["qkv"].shape[0], 3), interpret=cfg.interpret, alias_caches=alias,
            ar=ar, ar_tab=tab)
    if not alias:
        mo, res, kv, idx, sc = lax.optimization_barrier((mo, res, kv, idx, sc))
    return {"moe_out": mo, "residual": res, "kv_00": kv, "idx_00": idx, sn: sc}


def _case(name, t, cfg, fn):
    ops, pages = M._operands(t, cfg)
    ops = ops + ep32_operands(cfg, t)
    sn = C._scale_name(cfg, 0)
    outs = ("moe_out", "residual", "kv_00", "idx_00", sn)
    carry = {"moe_out": "residual", "kv_00": "kv_00", "idx_00": "idx_00", sn: sn}
    return C.Case(name, t, cfg, ops, fn, outs, carry, compare=outs, family="c32ep", meta=dict(pages=pages, layers=1))


def mkb_c32_ep(t, cfg):
    return _case("mkb_c32_ep", t, cfg, functools.partial(mkb_ep_fn, cfg=cfg))


def mkb_c32_ep_seq(t, cfg):
    return _case("mkb_c32_ep_seq", t, cfg, functools.partial(mkb_ep_fn, cfg=cfg, seq=True))


# ---- the EP MoE block alone: MKB (ep_layer.ep_moe, Kernel A body + EP routed) on served_ep_c32's operands ----------

def _canonical_tab(form, n):
    """The AR layout table of mb._devices' order on a tpu7x 2x2x1 slice (mesh index = 2 * chip + core, chips in
    sorted (x, y) order), for compiles without TPU devices; on TPU the bench mesh's own table is used."""
    import dataclasses

    from vllm_torchtpu.kernels.collectives import tp_all_reduce_hier as hier_ar
    from vllm_torchtpu.kernels.collectives import tp_all_reduce_rh as rh_ar

    @dataclasses.dataclass(frozen=True)
    class _Dev:
        id: int
        coords: tuple
        core_on_chip: int

    devs = [_Dev(i, ((i // 2) // 2, (i // 2) % 2, 0), i % 2) for i in range(n)]
    return (rh_ar if form.startswith("rh_") else hier_ar).layout_table(devs)


def ka_form(t, cfg):
    """Kernel A's AR form + layout table at T: the served form per T (hier full c32 T32 / T48, RH i8 T64, RH bf16
    T96); MKB_C32B_FORM=<T>:<form>[,...] overrides per T (e.g. 48:hier_ag, 64:rh_i8@4; MKB only); MKB_C32B_AR=flat
    keeps the flat protocol everywhere. Interpret (CPU): flat (the bench mesh's layout tables need TPU coords)."""
    from vllm_torchtpu.kernels.experimental.mkb.tools import c32b_cases as S
    g = S.geom(cfg)
    form = S.served_ar_form(t, g.h, g.ep)
    ar, tab = "flat", None
    if os.environ.get("MKB_C32B_AR", "served") == "served" and not cfg.interpret:
        over = dict(kv.split(":", 1) for kv in os.environ.get("MKB_C32B_FORM", "").split(",") if kv)
        if str(t) in over:
            form = over[str(t)]
        if form.startswith("hier_"):
            ar, tab = form, S._ar_args(g.ep, g.h)[5]
        elif form.startswith("rh_"):
            from vllm_torchtpu import envs
            ar = form if "@" in form else f"{form}@{max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_PARTS, 1)}"
            tab = S._ar_args(g.ep, g.h)[6]
        if form.startswith(("hier_", "rh_")) and tab is None:
            # deviceless AOT (no TPU device coords): the canonical tpu7x 2x2x1 layout table (same shapes / code)
            tab = _canonical_tab(form.split("@")[0], g.ep)
    return ar, tab


def mkb_ep_block(t, cfg, *, overlap=None, slots=None, name="mkb_ep_block"):
    """ep_layer.ep_moe on tools.c32b_cases.served_ep_c32's operands / outputs (xa, residual) -> (moe_out, residual):
    the per-layer EP block cost next to the served one (pair them for timing; bits differ: Kernel A's norm / router /
    shared / AR forms). overlap: ep_routed.overlap_knobs spec (None = MKB_EP_OVERLAP); slots: the stream's weight
    slots (None = SLOTS / MKB_C32B_SLOTS)."""
    slots = SLOTS.get(t, 3) if slots is None else slots
    from vllm_torchtpu.kernels.experimental.mkb import ep_layer
    from vllm_torchtpu.kernels.experimental.mkb.tools import c32b_cases as S
    g = S.geom(cfg)
    ops = S.operands(t, cfg, g)
    ar, tab = ka_form(t, cfg)

    def fn(o):
        w = {nm: o[f"{nm}_00"] for nm in S.W_NAMES}
        mo, res = ep_layer.ep_moe(o["xa"], o["residual"], w["norm_w"], w["gate_w"], w["bias"], w["sh_w1"], w["sh_s1"],
                                  w["sh_w2"], w["sh_s2"], w["ep_w13"][None], w["ep_s13"][None], w["ep_w2"][None],
                                  w["ep_s2"][None], w["ep_rx_moves"], jnp.zeros((), I32), n=cfg.n, rank_axis="x",
                                  num_experts=g.e, local=g.local, groups=g.groups, refine=1, skip_padded=True,
                                  slots=slots, ar=ar, ar_tab=tab, interpret=cfg.interpret, overlap=overlap,
                                  chunk=EPCHUNK.get(t, 1536))
        return {"moe_out": mo, "residual": res}

    return S.link(C.Case(name, t, cfg, ops, fn, ("moe_out", "residual"), S.CARRY,
                         compare=("moe_out", "residual"), family="c32b_ep",
                         meta=dict(layers=1, ar=ar)))


# ---- EP block + the next layer's front (residual add + RMSNorm + qkv), c32 (M1(b) of C32_FULL_SCOPE.md) -------
# Kernel A's qkvn epilogue runs over every AR form (flat, hier, RH: it consumes the second all-reduce's chunks in the
# protocol's landing order). Arms: served_ep_c32_front (served block + served front), mkb_ep_c32_flat_qkvn,
# mkb_ep_c32_form_front (served AR form per T + XLA front), mkb_ep_c32_form_qkvn (ka_form per T, i.e. the served form
# or MKB_C32B_FORM, + qkvn in-kernel). Overlap / slots: MKB_EP_OVERLAP / MKB_C32B_SLOTS (SLOTS), as mkb_ep_block.

NQ32 = (8 + 4) * 128  # per-rank qkv width (HQ 8 + 4 index / kv heads, D 128), as cases.served_layer


def front_xla(out, res, nw2, wq, sq, eps=1e-6):
    """The served next-layer front outside the kernel: bf16 residual add, Gemma RMSNorm in f32 (nw2 = 1 + w),
    split-e4m3 qkv_proj. Returns (qkv [T, Nq] bf16, new residual [T, H] bf16)."""
    from vllm_torchtpu.models.minimax_m3.fp8_split import split_e4m3_matmul
    r = (out.astype(F32) + res.astype(F32)).astype(jnp.bfloat16)
    rf = r.astype(F32)
    x = (rf * lax.rsqrt(jnp.mean(rf * rf, axis=-1, keepdims=True) + eps) * nw2[None, :]).astype(jnp.bfloat16)
    return split_e4m3_matmul(x, wq, sq), r


def _front32(name, t, cfg, body, compare=("residual",), gate_bf16=False, real=False):
    from vllm_torchtpu.kernels.experimental.mkb.tools import c32b_cases as S
    g = S.geom(cfg)
    ops = S.operands(t, cfg, g)
    if real and SERVED and g.h == 6144:
        # served placement + recorded routing (as ep32_operands): the served replica-moves table of served layer
        # C32Q_LAYER and the router bias +1 on the slots one real decode step hit at this T bucket (per-rank skew)
        mv, bias = served_moves(C32Q_LAYER, cfg.n), served_bias(t, C32Q_LAYER)
        rep = {"bias_00": bias, "ep_rx_moves_00": mv}
        ops = [dataclasses.replace(o, init=rep[o.name]) if rep.get(o.name) is not None else o for o in ops]
    if gate_bf16:  # the bf16 router-weight copy (served MKB: WS_GATE_BF16 / gate_bf16), cast at load time
        gw = next(o for o in ops if o.name == "gate_w_00")
        ops = ops + [C.Operand("gate_bf16_00", gw.shape, jnp.bfloat16, gw.sharded, weight=True,
                               derive=(lambda x: x.astype(jnp.bfloat16), (gw,)))]
    ops = ops + [
        C.Operand("nw2_00", (g.h,), F32, False, C.normal(0.1, 1.0)),
        C.Operand("wq_00", (g.h, NQ32), C.E4M3, True, C.normal(64.0), weight=True),
        C.Operand("sq_00", (NQ32,), jnp.bfloat16, True, C.const(2.0 ** -10))]

    def fn(o):
        qkv, res = body(o, g, S)
        return {"qkv": qkv, "residual": res}

    case = C.Case(name, t, cfg, ops, fn, ("qkv", "residual"), {"residual": "residual"}, compare=compare,
                  family="c32b_front", meta=dict(layers=1))
    return S.link(case)


def _mkb32(o, g, S, cfg, t, ar_sel, qkvn):
    from vllm_torchtpu.kernels.experimental.mkb import ep_layer
    ar, tab = "flat", None
    if ar_sel == "form":  # ka_form: the served form per T, MKB_C32B_FORM overrides, flat in interpret
        ar, tab = ka_form(t, cfg)
    elif ar_sel == "served" and not cfg.interpret:
        form = S.served_ar_form(t, g.h, g.ep)
        if form.startswith("hier_"):
            ar, tab = form, S._ar_args(g.ep, g.h)[5]
        elif form.startswith("rh_"):
            from vllm_torchtpu import envs
            ar, tab = f"{form}@{max(envs.TPU_TP_PALLAS_ALL_REDUCE_RH_PARTS, 1)}", S._ar_args(g.ep, g.h)[6]
        if form.startswith(("hier_", "rh_")) and tab is None:
            tab = _canonical_tab(form, g.ep)
    w = {nm: o[f"{nm}_00"] for nm in S.W_NAMES}
    nxt = (o["nw2_00"], o["wq_00"], o["sq_00"]) if qkvn else None
    return ep_layer.ep_moe(o["xa"], o["residual"], w["norm_w"], w["gate_w"], w["bias"], w["sh_w1"], w["sh_s1"],
                           w["sh_w2"], w["sh_s2"], w["ep_w13"][None], w["ep_s13"][None], w["ep_w2"][None],
                           w["ep_s2"][None], w["ep_rx_moves"], jnp.zeros((), I32), n=cfg.n, rank_axis="x",
                           num_experts=g.e, local=g.local, groups=g.groups, refine=1, skip_padded=True,
                           slots=SLOTS.get(t, 3), qkv_next=nxt, ar=ar, ar_tab=tab, interpret=cfg.interpret,
                           chunk=EPCHUNK.get(t, 1536))


def served_ep_c32_front(t, cfg):
    def body(o, g, S):
        out, res = S.served_ep_c32_fn(o["xa"], o["residual"], *[o[f"{nm}_00"] for nm in S.W_NAMES], t=t,
                                      valid=None, g=g, interpret=cfg.interpret)
        return front_xla(out, res, o["nw2_00"], o["wq_00"], o["sq_00"])
    return _front32("served_ep_c32_front", t, cfg, body)


def mkb_ep_c32_flat_qkvn(t, cfg):
    return _front32("mkb_ep_c32_flat_qkvn", t, cfg, lambda o, g, S: _mkb32(o, g, S, cfg, t, "flat", True))


def mkb_ep_c32_form_front(t, cfg):
    def body(o, g, S):
        out, res = _mkb32(o, g, S, cfg, t, "served", False)
        return front_xla(out, res, o["nw2_00"], o["wq_00"], o["sq_00"])
    return _front32("mkb_ep_c32_form_front", t, cfg, body)


def mkb_ep_c32_form_qkvn(t, cfg):
    """mkb_ep_c32_flat_qkvn on Kernel A's AR form per T (ka_form: served form or MKB_C32B_FORM): the next layer's
    front (add + norm + qkv) in-kernel over the hier / RH second all-reduce. Outputs (qkv, residual)."""
    return _front32("mkb_ep_c32_form_qkvn", t, cfg, lambda o, g, S: _mkb32(o, g, S, cfg, t, "form", True))


# c32full (T56..T128 MODE=full EP block, the ws_period interface): ep_moe with qkv_next (qkvn_late), the served AR form
# per T (ka_form), overlap / scope (ep_routed.scope_knobs) / slots from the arm name:
#   mkb_c32q_o.<ovl knobs +>_sc.<scope knobs +>_s<slots>, e.g. mkb_c32q_o.a+b2+d_sc.none_s3 (the old layout),
#   mkb_c32q_o.a+b2+d_sc.x+a+g+r+p_s3, mkb_c32q_o.a+b2+d_sc.x+a+g+r+p+c768_s5. Outputs (qkv, residual): pair with
#   served_ep_c32_front (served EP MoE + XLA front) for rel-L2, with each other for bits.
_C32Q_PREFIX = "mkb_c32q_"
# the served layer whose replica-moves table / recorded routing the c32q arms use (MKB_C32Q_LAYER, an EP layer)
C32Q_LAYER = int(os.environ.get("MKB_C32Q_LAYER", "31"))


def mkb_c32q(t, cfg, *, ovl, scope, slots, name):
    def body(o, g, S):
        from vllm_torchtpu.kernels.experimental.mkb import ep_layer
        ar, tab = ka_form(t, cfg)
        w = {nm: o[f"{nm}_00"] for nm in S.W_NAMES}
        return ep_layer.ep_moe(o["xa"], o["residual"], w["norm_w"], o["gate_bf16_00"], w["bias"], w["sh_w1"],
                               w["sh_s1"], w["sh_w2"], w["sh_s2"], w["ep_w13"][None], w["ep_s13"][None],
                               w["ep_w2"][None], w["ep_s2"][None], w["ep_rx_moves"], jnp.zeros((), I32), n=cfg.n,
                               rank_axis="x", num_experts=g.e, local=g.local, groups=g.groups, refine=1,
                               skip_padded=True, slots=slots, qkv_next=(o["nw2_00"], o["wq_00"], o["sq_00"]), ar=ar,
                               ar_tab=tab, interpret=cfg.interpret, overlap=ovl, chunk=g.chunk, scope=scope,
                               qkvn_late=True)
    return _front32(name, t, cfg, body, compare=("qkv", "residual"), gate_bf16=True, real=True)


def served_ep_c32_front_q(t, cfg):
    """served_ep_c32_front comparing qkv too (the c32full kit's reference)."""
    def body(o, g, S):
        out, res = S.served_ep_c32_fn(o["xa"], o["residual"], *[o[f"{nm}_00"] for nm in S.W_NAMES], t=t,
                                      valid=None, g=g, interpret=cfg.interpret)
        return front_xla(out, res, o["nw2_00"], o["wq_00"], o["sq_00"])
    return _front32("served_ep_c32_front_q", t, cfg, body, compare=("qkv", "residual"), gate_bf16=True, real=True)


def _c32q(attr):
    ovl, scope, slots = "", "", 3
    for tok in attr[len(_C32Q_PREFIX):].split("_"):
        if tok.startswith("o."):
            ovl = "" if tok[2:] == "none" else tok[2:]
        elif tok.startswith("sc."):
            scope = "" if tok[3:] == "none" else tok[3:]
        elif tok[:1] == "s" and tok[1:].isdigit():
            slots = int(tok[1:])
        else:
            raise AttributeError(attr)
    from vllm_torchtpu.kernels.experimental.mkb import ep_routed
    ep_routed.overlap_knobs(ovl)
    ep_routed.scope_knobs(scope)
    return functools.partial(mkb_c32q, ovl=ovl, scope=scope, slots=slots, name=attr)


# A/B arms of the routed region's overlap knobs in one mb job (same bits as mkb_ep_block; ep_routed.overlap_knobs):
#   mkb_ep_block_ovl_<knobs joined by _>[_s<slots>], e.g. mkb_ep_block_ovl_a_b, mkb_ep_block_ovl_a_b2_d_s3,
#   mkb_ep_block_ovl_none_s3 (no knob, 3 weight slots at every T).
_OVL_PREFIX = "mkb_ep_block_ovl_"


def __getattr__(attr):
    if attr.startswith(_C32Q_PREFIX):
        return _c32q(attr)
    if not attr.startswith(_OVL_PREFIX):
        raise AttributeError(attr)
    parts = attr[len(_OVL_PREFIX):].split("_")
    slots = None
    if parts and parts[-1][:1] == "s" and parts[-1][1:].isdigit():
        slots = int(parts.pop()[1:])
    from vllm_torchtpu.kernels.experimental.mkb import ep_routed
    knobs = ep_routed.overlap_knobs(",".join(p for p in parts if p != "none"))
    return functools.partial(mkb_ep_block, overlap=knobs, slots=slots, name=attr)
