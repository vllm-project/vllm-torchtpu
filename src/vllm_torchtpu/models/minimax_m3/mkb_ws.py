# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_BACKBONE_MODE=ws: the c32 whole-step program (kernels/experimental/mkb/ws_period) in serving.

A pure-decode step at a WS bucket T (mkb_backbone.ws_step) runs layers 0 .. WS_FIRST - 1 as the c32split attn mode does
(begin_step's prologue tables, the served MoE), then ONE op for layers WS_FIRST .. 59: c32 split attention + o_proj +
Kernel A (AR1 / norm / router / shared / AR2 + the next layer's qkv) with the TP-only v5 expert stream (dual layout),
fori over 4-layer periods. The op returns the residual stream after layer 59 and the aux hidden states the drafter
reads; the final norm runs after it (mkb_backbone.forward's full-mode tail).

Operands are the served stacks, read at per-layer rows inside the program (ws_period.Period.offs: row = off + stride *
layer, clamped for the last layer's stand-in qkvn):
  qk tables / norms   norm_hoist stacks (TPU_MINIMAX_M3_NORM_STACK; one f32 [H] stack interleaves input / post norms)
  o_proj, qkv_proj    mkb_layout XLA stacks "oproj" / "qkv" (TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS)
  shared expert       mkb_layout XLA stack "shared" (sh_gu / sh_dn)
  router, bias        mkb_layout copies ep_gate / ep_bias (copy_ep)
  routed experts      mkb_layout TP stacks (TPU_MOE_EXPERT_LAYOUT=dual, restack_tp)
  KV / index / scale  layer-major caches (TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK)
"""

import dataclasses
import functools
import logging
import os
from typing import Any

import jax
import jax.numpy as jnp
import torch
from jax.sharding import PartitionSpec as P

logger = logging.getLogger(__name__)
F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32

# the op's operands after C32_PLAN_OUT (all P(axis)); the stacks are whole tensors, read at rows in the program
WS_ARGS = ("qkv0", "res0", "sl", "bt", "cu", "kv", "idx", "sc", "qkt", "o_w", "o_s", "norms", "bias", "s1", "s2",
           "gate", "w1s", "w2s", "tw1", "ts1", "tw2", "ts2", "wq", "sq")
# EP tail (no dual): the routed experts are the restacked EP stacks + the replica-moves copy
WS_ARGS_EP = WS_ARGS[:WS_ARGS.index("tw1")] + ("w13", "s13", "w2", "s2e", "moves") + WS_ARGS[WS_ARGS.index("wq"):]


def ws_args(moe: str) -> tuple:
    return WS_ARGS_EP if moe == "ep" else WS_ARGS


# TPU_MINIMAX_M3_MK_WS_PRESHAPE: the bf16 per-row scale stacks ws_body widens to f32 [R, 1, N] (`r3`), built once
# at arm time as mkb_layout groups "ws_f32_<operand>" (with TPU_MINIMAX_M3_MK_WS_PRESHAPE_F32 also the f32 norm and
# routing-bias stacks, built on the host: `_preshape_f32`). Each is a relayout ([R, N] T(8,128) -> [R, 1, N]
# T(1,128)) the program otherwise runs on every step, and [R, 1, N] f32 is the device's default layout for that
# shape, so the program takes these as they are.
PRESHAPE_GROUP = "ws_f32_{}"


def _preshape(t: torch.Tensor) -> torch.Tensor:
    """`r3` of ws_body, run once outside the program: a bf16 [R, N] stack -> f32 [R, 1, N], same values. Only for
    narrower stacks: the widening writes a new buffer, while a reshape or same-dtype copy of an f32 stack stays a
    view on torch_tpu that a separate program relays out on every step (served xprof: execute_as_strided)."""
    if t.dtype == torch.float32:
        raise ValueError("an f32 stack takes _preshape_f32 (a device-side preshaped copy would be a view)")
    return t.reshape(t.shape[0], 1, -1).to(torch.float32)


def _preshape_f32(t: torch.Tensor) -> torch.Tensor:
    """`r3` of ws_body for an f32 [R, N] stack (TPU_MINIMAX_M3_MK_WS_PRESHAPE_F32): f32 [R, 1, N], same bits, built
    on the host and uploaded, so it is a new device buffer in [R, 1, N]'s default layout and no device program runs
    at arm time (on the device an f32 reshape or copy stays a view of the stack, see `_preshape`)."""
    if t.dtype != torch.float32:
        raise ValueError(f"_preshape_f32 takes an f32 stack, got {t.dtype}")
    return t.detach().cpu().reshape(t.shape[0], 1, -1).clone().to(t.device)


@dataclasses.dataclass(frozen=True)
class WsCfg:
    t: int
    axis: str
    n: int
    dcp: int
    hq: int
    d: int
    topk: int
    decode_rows: int
    eps: float
    first: int                # first program layer (decoder id)
    layers: int               # program layers (multiple of 4)
    rows0: tuple              # static scale row of layers first .. first + 3
    sc_share: int
    offs: tuple               # ws_period.Period.offs
    aux_rows: tuple           # decoder ids after which the residual stream is an aux hidden state
    ar: str | None            # Kernel A AR form (None / "flat" | "hier_*" | "rh_*")
    interpret: bool = False
    moe: str = "tp"           # "tp" (dual: v5 over the TP stacks) | "ep" (EP routed over the EP stacks)
    ep: tuple = ()            # moe ep: (num_experts, local, groups, refine, skip_padded, chunk, slots)


def _fit_rows(name: str, rows: list, first: int, hi=None) -> tuple:
    """(name, off, stride, hi) with rows[i] == off + stride * (first + i) for every i (else raise)."""
    if len(rows) < 2 or any(r is None for r in rows):
        raise RuntimeError(f"MODE=ws: {name}: rows {rows[:4]}... (not stacked)")
    stride = rows[1] - rows[0]
    off = rows[0] - stride * first
    bad = [i for i, r in enumerate(rows) if r != off + stride * (first + i)]
    if bad or stride <= 0:
        raise RuntimeError(f"MODE=ws: {name}: rows not an arithmetic sequence over the program layers ({rows})")
    return (name, int(off), int(stride), None if hi is None else int(hi))


def _norm_row(module: Any, buf: str):
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    r = module.__dict__.get(norm_hoist._ROW, {}).get(buf)
    return None if r is None else r


def arm_ws(plan: Any, layers: list, armed: Any, n: int) -> int:
    """MODE=ws on top of the c32split attn plan (built by _arm_attn_c32): the program's stacks, rows and one op per
    WS bucket in plan.ws_ops. Returns the program's layer count."""
    from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk  # noqa: F401  (Kernel A import order)
    from vllm_torchtpu.layers.adapter import mkb_layout
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    first = mb.WS_FIRST
    prog = layers[first:]
    nl = len(prog)
    if nl % 4 or nl == 0:
        raise RuntimeError(f"MODE=ws: {nl} program layers ({first}..{len(layers) - 1}) is not whole 4-layer periods")
    if any(not getattr(ly, "is_moe_layer", False) for ly in prog):
        raise RuntimeError("MODE=ws: a program layer is not a MoE layer")
    a0 = prog[0].self_attn
    st = mb._c32_statics(a0, n)
    ids = [ly.self_attn.layer_id for ly in prog]
    if ids != list(range(first, first + nl)):
        raise RuntimeError(f"MODE=ws: program layer ids {ids[:3]}... are not {first}..")
    rows0 = tuple(int(ly.self_attn.scale_row0) for ly in prog[:4])
    if any(int(ly.self_attn.scale_row0) != rows0[i % 4] for i, ly in enumerate(prog)):
        raise RuntimeError("MODE=ws: scale rows do not repeat every 4 layers")
    # ---- stack rows (each program operand: row = off + stride * layer id)
    offs = []
    # KV_STACK: caches [60, ...] by layer id, scale pages one row per share layers
    if not envs_kv_stack():
        raise RuntimeError("MODE=ws: needs TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK=1")
    offs.append(("kv", 0, 1, None))
    share = int(a0._scale_page_share(a0.layer_id))  # the method (layers per scale page), as mb._kv_rows
    if any(int(ly.self_attn._scale_page_share(ly.self_attn.layer_id)) != share for ly in prog):
        raise RuntimeError("MODE=ws: program layers disagree on the scale page share")
    qk = [_norm_row(ly.self_attn, norm_hoist.QK_TABLE) for ly in prog]
    qk_keys = {k for k, _ in qk if k is not None} if all(qk) else set()
    if len(qk_keys) != 1:
        raise RuntimeError("MODE=ws: q/k tables are not one norm_hoist stack (TPU_MINIMAX_M3_NORM_STACK)")
    offs.append(_fit_rows("qkt", [r for _, r in qk], first))
    post = [_norm_row(ly.post_attention_layernorm, norm_hoist._WEIGHT) for ly in prog]
    pre_next = [_norm_row(ly.input_layernorm, norm_hoist._WEIGHT) for ly in prog[1:]]
    nkeys = {k for k, _ in post + pre_next if k is not None} if all(post + pre_next) else set()
    if len(nkeys) != 1:
        raise RuntimeError("MODE=ws: post-attention / input norms are not one norm_hoist stack")
    offs.append(_fit_rows("nw", [r for _, r in post], first))
    own_last = _norm_row(prog[-1].input_layernorm, norm_hoist._WEIGHT)[1]
    offs.append(_fit_rows("nw2", [r for _, r in pre_next], first, hi=own_last))  # layer l + 1's input norm
    # MKB-only copies (XLA stacks under ws, copy_ep): rows follow the holders' order (decoder layers / MoE layers)
    from vllm_torchtpu import envs
    xla = {x.strip() for x in envs.TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS.replace("+", ",").split(",") if x.strip()}
    if not {"oproj", "shared", "qkv"} <= xla:
        raise RuntimeError("MODE=ws: needs TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS=oproj,shared,qkv (MKB-only copies)")
    for grp in ("oproj_w", "oproj_s", "qkv_w", "qkv_s", "sh_gu_w", "sh_gu_s", "sh_dn_w", "sh_dn_s", "ep_gate",
                "ep_bias"):
        if not mkb_layout.has(grp):
            raise RuntimeError(f"MODE=ws: mkb_layout stack {grp} missing")
    all_row = {id(ly): i for i, ly in enumerate(layers)}
    moe_row = {id(ly): i for i, ly in enumerate(ly_ for ly_ in layers if getattr(ly_, "is_moe_layer", False))}
    dec = [all_row[id(ly)] for ly in prog]
    moe = [moe_row[id(ly)] for ly in prog]
    offs.append(_fit_rows("o_w", dec, first))
    offs.append(_fit_rows("o_s", dec, first))
    offs.append(_fit_rows("wq", dec[1:], first, hi=dec[-1]))
    offs.append(_fit_rows("sq", dec[1:], first, hi=dec[-1]))
    for nm in ("w1s", "s1", "w2s", "s2", "gate", "bias"):
        offs.append(_fit_rows(nm, moe, first))
    routed = [ly.block_sparse_moe.experts.routed_experts for ly in prog]
    from vllm_torchtpu.layers.adapter import moe_tp_only
    moe_kind = "tp" if moe_tp_only.DUAL else "ep"
    ep_geo = ()
    if moe_kind == "tp":
        offs.append(_fit_rows("tw1", [mkb_layout.tp_row(r) for r in routed], first))
    else:
        from vllm_torchtpu.kernels.megablox import gmm_decode_stream as gds
        from vllm_torchtpu.layers.adapter import moe_redundant
        from vllm_torchtpu.models.minimax_m3 import mkb_c32_ep
        if not mkb_layout.has("ep_rx_moves"):
            raise RuntimeError("MODE=ws EP tail: no ep_rx_moves copy (replica moves table)")
        offs.append(_fit_rows("w13", [mkb_layout.ep_row(r) for r in routed], first))
        if [mkb_layout.ep_row(r) for r in routed] != moe:
            raise RuntimeError("MODE=ws EP tail: EP stack rows != MoE order (the moves copy's rows)")
        e_, local, groups = mkb_c32_ep.layer_geom(prog[0], n)
        spec = gds.parse_spec(envs.TPU_GMM_V2_DECODE_STREAM)
        from vllm_torchtpu.kernels.experimental.mkb import ws_period
        # skip_padded: the served flags, or TPU_MKB_WS_VALID_MASK (padding rows masked: no expert slot)
        ep_geo = (e_, local, groups, int(moe_redundant.MOVES_REFINE),
                  bool(envs.TPU_MOE_NVFP4_SKIP_PADDED and envs.TPU_MOE_SKIP_PADDED_TOKENS)
                  or ws_period.valid_mask_on(),
                  int(spec[0]) if spec else 1536)
    # ---- per-bucket ops
    aux = tuple(a - 1 for a in plan.aux if first <= a - 1 < first + nl)
    ar_map = _ar_forms()
    for t in mb.ws_program_buckets():  # TPU_MINIMAX_M3_MK_WS_PAD srcs run their dst's program (build_pad_ops)
        c = WsCfg(t=t, axis=plan.axis, n=n, dcp=st["dcp"], hq=st["q_heads"], d=int(a0.head_dim), topk=st["topk"],
                  decode_rows=st["decode_rows"], eps=float(a0.q_norm.variance_epsilon), first=first, layers=nl,
                  rows0=rows0, sc_share=share, offs=tuple(offs), aux_rows=aux, ar=ar_map.get(t), moe=moe_kind,
                  ep=ep_geo + ((EP_SLOTS.get(t, 3),) if ep_geo else ()))
        plan.ws_ops[t] = build_ws_op(plan.mesh, c, f"pallas::minimax_m3_mkb_ws_t{t}")
    plan.ws_cfg = {"first": first, "layers": nl, "aux": aux, "moe": moe_kind}
    if envs.TPU_MINIMAX_M3_MK_WS_PRESHAPE:
        S = mkb_layout._STACKS
        # the narrower (bf16) scale stacks; the f32 ones (routing bias, norms) only with PRESHAPE_F32, else they keep
        # the in-program reshape
        for nm, src in (("o_s", S["oproj_s"]), ("s1", S["sh_gu_s"]), ("s2", S["sh_dn_s"]), ("sq", S["qkv_s"])):
            if src.dtype != torch.float32:
                mkb_layout.add_derived(PRESHAPE_GROUP.format(nm), _preshape(src))
        if envs.TPU_MINIMAX_M3_MK_WS_PRESHAPE_F32:
            (n_key,) = nkeys
            for nm, src in (("norms", norm_hoist._STACKS[n_key]), ("bias", S["ep_bias"])):
                pre = _preshape_f32 if src.dtype == torch.float32 else _preshape
                mkb_layout.add_derived(PRESHAPE_GROUP.format(nm), pre(src))
        prefix = PRESHAPE_GROUP.format("")
        pre_bytes = sum(g["bytes"] for k, g in mkb_layout.stats()["groups"].items() if k.startswith(prefix))
        logger.warning("[mkb] MODE=ws: f32 [R, 1, N] stacks built once (TPU_MINIMAX_M3_MK_WS_PRESHAPE, _F32=%d): %s, "
                       "%.1f MiB", envs.TPU_MINIMAX_M3_MK_WS_PRESHAPE_F32,
                       sorted(k for k in mkb_layout.stats()["groups"] if k.startswith(prefix)), pre_bytes / 2**20)
    elif envs.TPU_MINIMAX_M3_MK_WS_PRESHAPE_F32:
        logger.warning("[mkb] MODE=ws: TPU_MINIMAX_M3_MK_WS_PRESHAPE_F32 has no effect without "
                       "TPU_MINIMAX_M3_MK_WS_PRESHAPE")
    plan.ws_pad_ops = build_pad_ops(plan.mesh, plan.axis, sorted(set(mb.ws_pad_map().values())))
    logger.warning("[mkb] MODE=ws: layers %d..%d in one program per T %s (aux after %s, AR %s, offs %s)", first,
                   first + nl - 1, sorted(plan.ws_ops), aux, ar_map, offs)
    return nl


# EP tail gmm_decode_stream slots per T (a DMA pipeline depth: same bits); 3 elsewhere (T16). 4 weight chunks in
# flight at T32-T96 (the 4th slot fits next to the program: deviceless AOT): with MKB_EP_OVERLAP knob e they all stream
# under the shared expert / replica moves / route prep; 5-6 slots measured slower at T48 / T64.
EP_SLOTS = {32: 4, 48: 4, 64: 4, 80: 4, 96: 4}


def envs_kv_stack() -> bool:
    from vllm_torchtpu import envs
    return bool(envs.TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK)


def _ar_forms() -> dict:
    """Kernel A AR form per WS bucket: MKB_WS_AR="32:hier_full,64:rh_i8q1@2,96:rh_bf16@2". Default: hier full at
    32 / 48, then the RH i8q1 all-reduce the per-op path runs at these rows (RH bf16: T80 / T96 4-8% slower)."""
    spec = os.environ.get("MKB_WS_AR", "32:hier_full,48:hier_full,64:rh_i8q1@2,80:rh_i8q1@2,96:rh_i8q1@2")
    # ";" separates too: EXTRA_SERVER_ENV is comma-joined, so a served arm writes "32:hier_full;96:hier_full"
    return {int(a): b for a, b in (kv.split(":", 1) for kv in spec.replace(";", ",").split(",") if kv)}


def ws_body(c: WsCfg):
    """The op body: C32_PLAN_OUT + WS_ARGS -> (qkv after the last layer, residual, aux [A, T, H])."""
    from vllm_torchtpu.kernels import stacked as stacked_ops
    from vllm_torchtpu.kernels.experimental.mkb import c32_layer, ws_period, ws_tp_tail
    from vllm_torchtpu.kernels.experimental.mkb.layer_adapter import _s_table
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    plan_fn = mb._c32_plan_fn(c.n // c.dcp, c.dcp, c.topk, c.decode_rows, c.hq)

    def body(*args):
        it = iter(args)
        p = {nm: next(it) for nm in mb.C32_PLAN_OUT}
        o = {nm: next(it) for nm in ws_args(c.moe)}
        qkv0, res0 = o["qkv0"], o["res0"]
        t, h = res0.shape
        kv, idx, sc = o["kv"], o["idx"], o["sc"]
        kv1, idx1, sc1 = (stacked_ops.layer_view(x) for x in (kv, idx, sc))
        sds = lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype)  # noqa: E731
        cs_real, plan_real = jax.eval_shape(plan_fn, sds(o["sl"]), sds(o["bt"]), sds(o["cu"]),
                                            jax.ShapeDtypeStruct((3,), I32), jax.ShapeDtypeStruct((t,), I32),
                                            jax.ShapeDtypeStruct((1,), I32), jax.ShapeDtypeStruct((1,), I32),
                                            jax.ShapeDtypeStruct((1, p["cos_sin"].shape[1]), p["cos_sin"].dtype),
                                            sds(p["had"]), sds(kv1), sds(idx1), sds(sc1))
        cut = lambda x, r: x[tuple(slice(0, d) for d in r.shape)]  # noqa: E731
        leaves, tree = jax.tree_util.tree_flatten(plan_real)
        vals = [cut(p[nm], r) for nm, r in zip(mb.C32_PLAN_OUT[1:-1], leaves[:-1])]
        plan = jax.tree_util.tree_unflatten(tree, vals + [p["small_ok"].reshape(-1)[0] != 0])
        cos_sin = cut(p["cos_sin"], cs_real)
        o_w = o["o_w"]
        geom = c32_layer.C32Geom(t=t, h=int(o_w.shape[-1]), nq_heads=c.hq, d=c.d, rotary=int(cos_sin.shape[1]),
                                 nq=int(qkv0.shape[1]), eps=c.eps, n=c.n, dcp=c.dcp, topk=c.topk)
        me = plan.vrank.reshape(1).astype(I32)
        form = None if c.ar in (None, "flat") else (c.ar[5:] if c.ar.startswith("hier_") else c.ar)
        tab = _ar_tab(c.ar)
        gate = o["gate"]
        w1s = o["w1s"]
        r3 = lambda x: x.reshape(x.shape[0], 1, -1).astype(F32)  # noqa: E731  [R, N] -> [R, 1, N] f32
        small = dict(nw=r3(o["norms"]), bias=r3(o["bias"]), s1=r3(o["s1"]), s2=r3(o["s2"]), gate=gate, w1s=w1s,
                     w2s=o["w2s"])
        if c.moe == "ep":
            from vllm_torchtpu.kernels.experimental.mkb import ep_layer
            e_, local, groups, refine, skip_padded, chunk, slots = c.ep
            tm = ep_layer.ep_stage(n=c.n, t=t, h=h, f=int(o["w2"].shape[2]), e=int(gate.shape[1]),
                                   is2=int(w1s.shape[-1]), num_experts=e_, local=local, groups=groups,
                                   num_moves=int(o["moves"].shape[1]) // 2, rank_axis=c.axis, gate_dtype=gate.dtype,
                                   sw_dtype=w1s.dtype, nq=int(qkv0.shape[1]), scale_pairs=o["s13"].dtype == I32,
                                   refine=refine, skip_padded=skip_padded, slots=slots, chunk=chunk, hier=form,
                                   interpret=c.interpret, qkvn_late=True, max_bucket=ws_period.STREAM_MAX_BUCKET)
            ep_ops = dict(small, w13=o["w13"], s13=o["s13"], w2=o["w2"], s2e=o["s2e"], moves=o["moves"])
        else:
            tm = ws_tp_tail.tp_stage(n=c.n, t=t, h=h, e=int(gate.shape[1]), is2=int(w1s.shape[-1]),
                                     f=int(o["tw2"].shape[2]), rank_axis=c.axis, nq=int(qkv0.shape[1]),
                                     gate_dtype=gate.dtype, sw_dtype=w1s.dtype, hier=form, interpret=c.interpret)
            ep_ops = dict(small, tw1=o["tw1"], ts1=o["ts1"], tw2=o["tw2"], ts2=o["ts2"])
        nxt_ops = dict(nw2=r3(o["norms"]), wq=o["wq"], sq=r3(o["sq"]))
        period = ws_period.Period(nl=4, n=c.layers // 4, rows0=c.rows0, base=c.first, sc_share=c.sc_share,
                                  offs=c.offs)
        res = ws_period.ws_period_call(
            plan, (o["sl"], o["bt"], o["cu"]), qkv0, res0, cos_sin, o["qkt"], kv, idx, sc, o_w, r3(o["o_s"]),
            _s_table(c.interpret), me, ep_ops, nxt_ops, period=period, geom=geom, ep=tm, ar_tab=tab,
            interpret=c.interpret, alias_caches=c.interpret, ka_barrier_skip=True, ka_pre=True,
            aux_rows=c.aux_rows)
        qkv, resid = res[0], res[1]
        aux = res[-1] if c.aux_rows else jnp.zeros((1, t, h), BF16)
        return qkv, resid, aux

    return body


def _ar_tab(ar: str | None):
    """The AR form's layout table (tp_all_reduce_hier / tp_all_reduce_rh), as mkb_c32_ep's arm builds it."""
    if ar in (None, "flat"):
        return None
    from vllm_torchtpu.kernels.experimental.mkb import c32b_mb
    return c32b_mb._canonical_tab(ar[5:] if ar.startswith("hier_") else ar, 8)


def build_ws_op(mesh, c: WsCfg, name: str):
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    args = mb.C32_PLAN_OUT + ws_args(c.moe)
    iq, ir = args.index("qkv0"), args.index("res0")
    na = max(1, len(c.aux_rows))

    def fake(*a):
        q, r = a[iq], a[ir]
        return (q.new_empty(q.shape, dtype=torch.bfloat16), r.new_empty(r.shape, dtype=torch.bfloat16),
                r.new_empty((na,) + tuple(r.shape), dtype=torch.bfloat16))

    spec = P(c.axis)
    return mb._jax_op(name, mesh, ws_body(c), args, tuple(spec for _ in args), (spec, spec, P(None, c.axis)), fake,
                      over={})


def build_pad_ops(mesh, axis: str, dsts) -> dict:
    """TPU_MINIMAX_M3_MK_WS_PAD: per dst row count a pad op ([T, ...] -> [dst, ...], zero rows appended) and one
    "unpad" op ((y [dst, ...], like [T, ...]) -> y[:T]). Per-rank bodies (P(axis) on dim 0, as the WS op's operands);
    the fakes give static dst / like's T, so model.forward's trace never allocates from the symbolic T (a lifted
    SymInt input would differ from the served trace's input list, shape_variants)."""
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    if not dsts:
        return {}
    spec = P(axis)
    ops = {}
    for d in dsts:
        def pad_fake(x, d=d):
            return x.new_empty((d,) + tuple(x.shape[1:]))

        ops[d] = mb._jax_op(f"pallas::minimax_m3_mkb_ws_pad_t{d}", mesh, functools.partial(pad_rows_body, rows=d),
                            ("x",), (spec,), spec, pad_fake, over={})

    def unpad_fake(y, like):
        return y.new_empty((like.shape[0],) + tuple(y.shape[1:]))

    ops["unpad"] = mb._jax_op("pallas::minimax_m3_mkb_ws_unpad", mesh, unpad_rows_body, ("y", "like"), (spec, spec),
                              spec, unpad_fake, over={})
    return ops


def pad_rows_body(x, rows: int):
    """The pad op's per-rank body: x [T, ...] with rows - T zero rows appended."""
    if x.shape[0] > rows:
        raise ValueError(f"MODE=ws pad: {x.shape[0]} rows > dst {rows}")
    return jnp.pad(x, ((0, rows - x.shape[0]),) + ((0, 0),) * (x.ndim - 1))


def unpad_rows_body(y, like):
    """The unpad op's per-rank body: y's first like.shape[0] rows."""
    return y[:like.shape[0]]


def operands(inner: Any, plan: Any, step: dict, qkv0: torch.Tensor, res0: torch.Tensor) -> list:
    """The op's inputs for this step (the served stacks + the step's prologue tables / meta)."""
    from vllm.forward_context import get_forward_context

    from vllm_torchtpu.layers.adapter import mkb_layout
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    first = plan.ws_cfg["first"]
    ly0 = inner.layers[first]
    attn = ly0.self_attn
    md = get_forward_context().attn_metadata[attn.kv_cache.prefix]
    S = mkb_layout._STACKS
    qk_key = _norm_row(attn, norm_hoist.QK_TABLE)[0]
    n_key = _norm_row(ly0.post_attention_layernorm, norm_hoist._WEIGHT)[0]
    routed0 = ly0.block_sparse_moe.experts.routed_experts
    if plan.ws_cfg.get("moe") == "ep":
        w13, w2e, s13, s2e = mkb_layout.ep_operands(routed0)
        experts = [w13, s13, w2e, s2e, S["ep_rx_moves"]]
    else:
        experts = list(mkb_layout.tp_operands(routed0))
    p = step["p"]

    def pre(nm: str, t: torch.Tensor) -> torch.Tensor:
        return S.get(PRESHAPE_GROUP.format(nm), t)

    return [*[p[nm] for nm in mb.C32_PLAN_OUT], qkv0, res0, md.seq_lens, md.block_tables, md.query_start_loc,
            attn.kv_cache.kv_cache, attn.index_cache.kv_cache, attn.scale_cache.kv_cache, norm_hoist._STACKS[qk_key],
            S["oproj_w"], pre("o_s", S["oproj_s"]), pre("norms", norm_hoist._STACKS[n_key]), pre("bias", S["ep_bias"]),
            pre("s1", S["sh_gu_s"]),
            pre("s2", S["sh_dn_s"]), S["ep_gate"], S["sh_gu_w"], S["sh_dn_w"], *experts, S["qkv_w"],
            pre("sq", S["qkv_s"])]


def forward(inner: Any, plan: Any, step: dict, hidden_states: torch.Tensor, residual: torch.Tensor,
            aux_hidden_states: list) -> torch.Tensor:
    """Layers first..59 of a WS step: the served front of layer `first` (input norm + residual add + qkv), the program,
    the aux hidden states, the final norm."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    first = plan.ws_cfg["first"]
    t = hidden_states.shape[0]
    qkv0, res0 = mb._front(inner.layers[first], hidden_states, residual, t)
    # the op by window (bound comparisons): plan.ws_ops[t] would hash the symbolic T and pin the token dim
    op = None
    for (lo, hi), b in zip(mb.ws_windows(), mb.ws_buckets()):
        if lo < t < hi:
            op = plan.ws_ops[b]
    _, resid, aux = op(*operands(inner, plan, step, qkv0, res0))
    copy = envs.TPU_MINIMAX_M3_MK_WS_AUX_COPY
    for k, _ in enumerate(plan.ws_cfg["aux"]):
        aux_hidden_states.append(aux[k].clone() if copy else aux[k])
    # the last layer's qkv is a stand-in; the stream is the residual (the served final norm adds nothing)
    return inner.norm(resid)
