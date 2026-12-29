# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_BACKBONE_MODE=ws with ATTN_KIND=dcp4: the c48 / c56 whole-step program (mkb/ws_dcp4) in serving.

A pure-decode step at a WS bucket T (TPU_MINIMAX_M3_MK_WS_BUCKETS, inside MIN..MAX_TOKENS) runs layers 0 .. FIRST - 1
served (the dense layers and the first MoE layer: the program needs whole even periods aligned to the scale-page
pairs), then layers FIRST .. 59 as calls of LAYERS layers (TPU_MINIMAX_M3_MK_WSD_LAYERS, default 14) of ONE compiled
whole-step program per T (the call's first layer is an operand), each = per layer the DCP 4 attention + o_proj +
Kernel A / EP MoE block (+ replica moves under VLLM_TPU_MOE_REDUNDANT_EXPERTS) with the next layer's qkv, fori over
periods of NL layers; then the final norm. Other T stay served (no per-layer MK path).

Why calls of a few layers, not 1-2 calls of 28: the DCP 4 head-parallel served ops refuse the layer-major KV stacks
(msa.py, kv_heads != 1), so the caches stay per layer and the program picks each layer's arrays per DMA (refswitch:
one DMA issue per candidate layer at every DMA site); the code grows with the candidates (AOT T96, 2 layer bodies:
4 candidates +8% LLO bundles over the stacked form, 8 candidates +40%).

Operands:
  KV / index / scale  TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: the layer-major stacks (kv / index row = decoder id, scale
                      row = id // 2), read at the layer's row (no per-DMA switch; default 2 calls of 28 layers).
                      Otherwise the served per-layer caches: lists per call (scale: one per layer pair), chosen per
                      DMA in the program (mkb/refswitch; default calls of 4 layers)
  o_proj              the served per-layer weight (the replicated [blocks, Hl D, H] form at block 0, as mkb_c48) and
                      f32 scale, lists per call (refswitch; an XLA stack copy of the replicated weight is ~2.8 GiB)
  q/k tables, norms   norm_hoist stacks (TPU_MINIMAX_M3_NORM_STACK)
  shared expert, the  the served per-layer weights / scales, lists per call (refswitch; no XLA_STACKS copies)
  next qkv_proj
  router, bias,       mkb_layout copy_ep (bf16 router under MODE=ws), ep_rx_moves (rx2 only)
  replica moves
  routed experts      mkb_layout EP stacks (TPU_MINIMAX_M3_MK_BACKBONE_RESTACK=1)
Each call computes the step's tables itself (mkb.prologue, DCP 4) from the step metadata, as mkb_c48's group ops.

Per-T form TPU_MINIMAX_M3_MK_WSD_FORM "<T>=<field>:<field>...;..." over DEFAULT_FORMS, fields: pre=<bar|nobar[+q]|->
(ws_dcp4 stage_pre), ows=<0|1> (o_w in the attention scope), s<slots>, rc<rows> (routed row chunk, 0 = one chunk),
ka=<knobs> (Kernel A phase layout), sc=<EP scope>, ar=<AR form>, ovl=<routed schedule knobs, "+"-joined>, mb<rows> (the routed
stream's largest row bucket, a multiple of 16: fewer bucket bodies in the stream loop, a group past it streams its expert
once per mb rows; 0 = the plan's cap). Same bits for every choice (the knobs move buffers
and copies only); the numerics are the per-layer dcp4 MK chain's (mkb.dcp4_layer.layers_dcp4: tests compare bitwise).
"""

import dataclasses
import logging
import os
import time
from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import torch
from jax import lax
from jax.sharding import PartitionSpec as P

from vllm_torchtpu import envs

logger = logging.getLogger(__name__)
F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32

KIND = "dcp4"
EP_SCOPE = "x+a+g+r+p+k"
OVERLAP = "a,b2,d"
AR = "rh_bf16@4"
FIRST_ENV = "TPU_MINIMAX_M3_MK_WSD_FIRST"
LAYERS_ENV = "TPU_MINIMAX_M3_MK_WSD_LAYERS"
NL_ENV = "TPU_MINIMAX_M3_MK_WSD_NL"
FORM_ENV = "TPU_MINIMAX_M3_MK_WSD_FORM"


@dataclasses.dataclass(frozen=True)
class WsdForm:
    pre: str = ""          # ws_dcp4 stage_pre ("" = per-stage rounds)
    ows: int = 0           # o_w / o_s in the attention scope
    slots: int = 3         # EP stream slots
    rc: int = 0            # routed row chunk (0 = one chunk)
    ka: str = "a+y"        # Kernel A phase layout (ws: without "o")
    scope: str = EP_SCOPE  # EP routed scope (MKB_EP_SCOPE form; "+c<rows>" = stream chunk)
    ar: str = AR           # Kernel A AR form
    ovl: str = OVERLAP     # the routed region's schedule knobs (ep_routed.overlap_knobs; same bits for every set)
    mb: int = 0            # the routed stream's largest row bucket (EpGeom.max_bucket; 0 = the plan's own cap)


# W1 TPU (exos j-2c535444, L8, ctx 40-200k): T96 / T128 nobar+q (WSN) 288 / 308 us per layer; T192 one routed chunk +
# o_w scoped + bar+q (WCB) 391.6. T256 / T288: 2 slots, stream chunk 1024, routed row chunks 128 / 96 (W2 AOT: without
# c1024 64.09 / 64.47 MiB > 63.94; one routed chunk at T256 72.6 MiB), c48full/W2W3.md.
DEFAULT_FORMS = {
    96: WsdForm(pre="nobar+q"),
    128: WsdForm(pre="nobar+q"),
    192: WsdForm(pre="bar+q", ows=1, scope=EP_SCOPE + "+c1024"),
    256: WsdForm(pre="bar+q", ows=1, slots=2, rc=128, scope=EP_SCOPE + "+c1024"),
    288: WsdForm(pre="bar+q", ows=1, slots=2, rc=96, scope=EP_SCOPE + "+c1024"),
}
# the step prologue op's inputs (cos_sin_cache: the step's rotary rows [T, 64], gathered once in forward)
PRO_META = ("seq_lens", "block_tables", "query_start_loc", "request_distribution", "dcp_rank", "cos_sin_cache",
            "is_padding", "kv0", "idx0")
# the call ops' step inputs (the prologue's plan leaves come in as the list "plan")
META = ("seq_lens", "block_tables", "query_start_loc", "request_distribution", "dcp_rank", "is_padding", "tp_rank")
# per-layer operands read in place (refswitch): caches, o_proj, shared expert, the next layer's qkv
LISTS = ("kv", "idx", "sc", "o_w", "o_s", "w1s", "s1", "w2s", "s2", "wq", "sq")
CACHES = ("kv", "idx", "sc")


def lists_of(c) -> tuple:
    """The per-layer list operands of a call (TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: the caches are stacks instead)."""
    return tuple(n for n in LISTS if not (c.kvs and n in CACHES))
STACKS = ("qkt", "norms", "bias", "gate", "w13", "s13", "w2", "s2e")


def first() -> int:
    return int(os.environ.get(FIRST_ENV, "4") or 4)


def call_layers() -> int:
    """Layers per call (TPU_MINIMAX_M3_MK_WSD_LAYERS, default 14 = 4 calls). Every call site carries its own copy of
    the program's code in the step executable (a step of 14 calls of 4 layers: 14 x 12.8 MiB at T96, the served
    program sizes 183-320 MiB that thrashed HBM at GMU 0.95), while the per-DMA layer switch (refswitch) grows the
    code per candidate layer: per T, 4 calls of 14 layers ~4 x 27 MiB (AOT T128 / T256)."""
    from vllm_torchtpu import envs as _envs
    # layer-major KV stacks: no per-DMA cache switch, so few long calls (c32 lesson: 2 calls of 28 layers);
    # per-layer caches: every candidate layer costs code at each cache DMA site (served 14-layer calls ran ~2x
    # slower than 4-layer ones: imem overlay loads), so short calls
    default = "28" if _envs.TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK else "4"
    return max(2, int(os.environ.get(LAYERS_ENV, default) or default))


def period_nl() -> int:
    return int(os.environ.get(NL_ENV, "2") or 2)


def forms(spec: str | None = None) -> dict:
    """{T: WsdForm}: DEFAULT_FORMS with TPU_MINIMAX_M3_MK_WSD_FORM entries on top (each field optional)."""
    out = dict(DEFAULT_FORMS)
    spec = os.environ.get(FORM_ENV, "") if spec is None else spec
    for item in filter(None, (x.strip() for x in spec.split(";"))):
        t, sep, rest = item.partition("=")
        if not sep:
            raise ValueError(f"{FORM_ENV}: bad item {item!r} (<T>=<field>:<field>...)")
        t = int(t)
        kw = dataclasses.asdict(out.get(t, WsdForm()))
        for fld in filter(None, rest.split(":")):
            if fld.startswith("pre="):
                kw["pre"] = "" if fld[4:] in ("-", "0") else fld[4:]
            elif fld.startswith("ows="):
                kw["ows"] = int(fld[4:])
            elif fld.startswith("ka="):
                kw["ka"] = fld[3:]
            elif fld.startswith("sc="):
                kw["scope"] = fld[3:]
            elif fld.startswith("ar="):
                kw["ar"] = fld[3:]
            elif fld.startswith("ovl="):
                kw["ovl"] = fld[4:].replace("+", ",")
            elif fld.startswith("mb") and fld[2:].isdigit():
                kw["mb"] = int(fld[2:])
            elif fld.startswith("rc") and fld[2:].isdigit():
                kw["rc"] = int(fld[2:])
            elif fld.startswith("s") and fld[1:].isdigit():
                kw["slots"] = int(fld[1:])
            else:
                raise ValueError(f"{FORM_ENV}: unknown field {fld!r} in {item!r}")
        out[t] = WsdForm(**kw)
    return out


@dataclasses.dataclass(frozen=True)
class WsdCfg:
    """The statics of one call op (T is the bucket it is traced at; the rest from the operands' shapes)."""
    t: int
    axis: str
    n: int
    base: int            # first layer of the first call (decoder id; the call's own is the "base" operand)
    layers: int          # layers per call
    nl: int              # period layers
    rows0: tuple         # static scale row per period position
    offs: tuple          # ws_period.Period.offs (stack rows of the program operands by decoder id)
    aux_rows: tuple      # decoder ids (any call's) after which the residual stream is an aux hidden state
    form: WsdForm
    num_experts: int
    local: int
    groups: int
    num_moves: int
    refine: int
    skip_padded: bool
    chunk: int
    routed_scale: float = 2.0
    eps: float = 1e-6
    topk: int = 16
    decode_rows: int = 8
    h: int = 6144
    interpret: bool = False
    kvs: bool = False    # TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK: kv / idx [L, ...] by decoder id, scale [L / 2, ...]


def arg_names(c: WsdCfg) -> tuple:
    return (META + ("plan", "base", "qkv", "res") + lists_of(c) + (CACHES if c.kvs else ()) + STACKS
            + (("moves",) if c.num_moves else ()))


def _plan_meta(o, t, cos_sin):
    from vllm_torchtpu.kernels.experimental.mkb import prologue as pro
    return pro.StepMeta(seq_lens=o["seq_lens"], block_tables=o["block_tables"], query_start_loc=o["query_start_loc"],
                        request_distribution=o["request_distribution"], positions=jnp.arange(t, dtype=I32),
                        dcp_rank=o["dcp_rank"].reshape(-1)[:1].astype(I32), cos_sin_cache=cos_sin,
                        is_padding=o["is_padding"])


def _plan_cfg(c, kv0, idx0):
    from vllm_torchtpu.kernels.experimental.mkb import prologue as pro
    return pro.PrologueCfg(kv_cache=kv0, index_cache=idx0, dcp=4, topk=c.topk, decode_rows=c.decode_rows,
                           dcp4=True, index_heads=2)


def prologue_body(c: "WsdCfg"):
    """The step prologue op's per-rank body (once per step, shared by every call): PRO_META -> the StepPlan's leaves
    (0-d leaves as [1]). cos_sin_cache is the step's rotary rows, read at rows 0..T-1 (positions = arange): the same
    values as the rotary cache at the step's positions. kv0 / idx0: one layer's caches (shapes only)."""
    from vllm_torchtpu.kernels.experimental.mkb import prologue as pro

    def body(*args):
        o = dict(zip(PRO_META, args))
        t = c.t
        kv0, idx0 = o["kv0"], o["idx0"]
        if kv0.ndim == 5:  # layer-major stacks: one layer's value for the statics (shapes only; the slice is dead)
            kv0, idx0 = kv0[0], idx0[0]
        plan = pro.prologue(_plan_meta(o, t, o["cos_sin_cache"][:t]), T=t, cfg=_plan_cfg(c, kv0, idx0))
        return tuple(x.reshape(1) if x.ndim == 0 else x for x in jax.tree_util.tree_leaves(plan))

    return body


def _plan_struct(c: "WsdCfg", o, kv0, idx0):
    """(treedef, leaf ShapeDtypeStructs) of the step plan at T = c.t for these step inputs (no compute)."""
    from vllm_torchtpu.kernels.experimental.mkb import prologue as pro
    sds = lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype)  # noqa: E731

    def f(sl, bt, cu, dist, dr, pad, cs, kv0_, idx0_):
        m = dict(seq_lens=sl, block_tables=bt, query_start_loc=cu, request_distribution=dist, dcp_rank=dr,
                 is_padding=pad)
        return pro.prologue(_plan_meta(m, c.t, cs), T=c.t, cfg=_plan_cfg(c, kv0_, idx0_))
    shp = jax.eval_shape(f, *(sds(o[k]) for k in ("seq_lens", "block_tables", "query_start_loc",
                                                  "request_distribution", "dcp_rank", "is_padding")),
                         jax.ShapeDtypeStruct((c.t, 64), BF16), sds(kv0), sds(idx0))
    leaves, tree = jax.tree_util.tree_flatten(shp)
    return tree, leaves


def call_body(c: WsdCfg, tab=None):
    """The per-rank body: META + the step plan's leaves (the shared prologue op's outputs) + base, qkv, res + the
    call's per-layer lists + the stacks -> (qkv after the call's last layer, residual, aux [max(1, A), T, H])."""
    from vllm_torchtpu.kernels.experimental.mkb import dcp4_layer, ws_dcp4
    from vllm_torchtpu.models.minimax_m3.mkb_ws import r3_arg

    names = arg_names(c)

    def body(*args):
        o = dict(zip(names, args))
        qkv, res = o["qkv"], o["res"]
        t = int(qkv.shape[0])
        if t != c.t:
            raise ValueError(f"mkb ws_dcp4 op of T{c.t} traced at T={t}")
        f = c.form
        if c.kvs:  # layer-major stacks, read at the layer's row (scale: row // 2)
            kv, idx, sc = o["kv"], o["idx"], o["sc"]
        else:
            kv, idx, sc = list(o["kv"]), list(o["idx"]), list(o["sc"])
        o_w, o_s = list(o["o_w"]), list(o["o_s"])
        me = (lax.axis_index(c.axis) if c.interpret else o["tp_rank"]).reshape(1).astype(I32)
        dcp_rank = o["dcp_rank"].reshape(-1)[:1].astype(I32)
        # the step plan from the shared prologue op (its leaves; 0-d ones came as [1])
        tree, shp = _plan_struct(c, o, kv[0], idx[0])
        got = list(o["plan"])
        if len(got) != len(shp):
            raise ValueError(f"mkb ws_dcp4 T{t}: {len(got)} plan leaves, expected {len(shp)}")
        plan = jax.tree_util.tree_unflatten(tree, [g.reshape(r.shape) for g, r in zip(got, shp)])
        valid = jnp.sum(jnp.logical_not(o["is_padding"].reshape(-1)[:t]).astype(I32))
        gate, w1s, w2 = o["gate"], list(o["w1s"]), o["w2"]
        ep = ws_dcp4.ep_stage_dcp4(
            t, n=c.n, h=c.h, f=int(w2.shape[2]), e=int(gate.shape[1]), is2=int(w1s[0].shape[-1]),
            num_experts=c.num_experts, local=c.local, nq=int(qkv.shape[1]), gate_dtype=gate.dtype,
            sw_dtype=w1s[0].dtype, scale_pairs=o["s13"].dtype == I32, rank_axis=c.axis, chunk=c.chunk, slots=f.slots,
            ar=f.ar, interpret=c.interpret, scope=f.scope, row_chunk=f.rc if 0 < f.rc < t else None, ka_scope=f.ka,
            groups=c.groups, num_moves=c.num_moves, refine=c.refine, routed_scale=c.routed_scale, eps=c.eps,
            max_bucket=f.mb or None)
        moves = o["moves"] if c.num_moves else jnp.zeros((int(o["w13"].shape[0]), 2), I32)
        row = lambda xs: [x.reshape(1, -1).astype(F32) for x in xs]  # noqa: E731  (small per-layer rows, f32)
        ep_ops = dict(nw=r3_arg(o["norms"]), bias=r3_arg(o["bias"]), s1=row(o["s1"]), s2=row(o["s2"]),
                      gate=gate, w1s=w1s, w2s=list(o["w2s"]), w13=o["w13"], s13=o["s13"], w2=w2, s2e=o["s2e"],
                      moves=moves)
        nxt_ops = dict(nw2=r3_arg(o["norms"]), wq=list(o["wq"]), sq=row(o["sq"]))
        period = ws_dcp4.Period(nl=c.nl, n=c.layers // c.nl, rows0=c.rows0, base=c.base, sc_share=2, offs=c.offs)
        out = ws_dcp4.ws_dcp4_call(
            plan, (o["seq_lens"], o["block_tables"], o["query_start_loc"]), qkv, res, plan.cos_sin, o["qkt"], kv, idx,
            sc, o_w, o_s, me, dcp_rank, ep_ops, nxt_ops, period=period,
            geom=dcp4_layer.Dcp4Geom(t=t, h=c.h), ep=ep, ar_tab=None if f.ar == "flat" else tab, ovl=f.ovl,
            interpret=c.interpret, alias_caches=c.interpret, aux_rows=c.aux_rows, valid=valid, stage_pre=f.pre,
            ow_scoped=f.ows, base=o["base"].reshape(-1)[:1])
        aux = out[5] if c.aux_rows else jnp.zeros((1, t, c.h), BF16)
        return out[0], out[1], aux

    return body


def build_prologue_op(mesh, c: WsdCfg, n_leaves: int, name: str):
    """The step prologue op of bucket c.t (one per step; its fake gives the plan leaves' static shapes at T = c.t)."""
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    body = prologue_body(c)

    def fake(*a):
        # never read the symbolic T (cos_sin_cache rows): a size read would guard the compile range's token dim
        tsized = {"cos_sin_cache": (c.t, 64), "is_padding": (c.t,)}  # T-sized (maybe symbolic): the bucket's T
        shapes = [jax.ShapeDtypeStruct(tsized[n] if n in tsized else tuple(int(d) for d in x.shape),
                                       mb._jdt(x.dtype)) for n, x in zip(PRO_META, a)]
        res = jax.eval_shape(body, *shapes)
        return tuple(torch.empty(r.shape, dtype=mb._tdt(r.dtype), device=a[0].device) for r in res)

    spec = P(c.axis)
    return mb._jax_op(name, mesh, body, PRO_META, tuple(spec for _ in PRO_META),
                      tuple(spec for _ in range(n_leaves)), fake, over={})


def plan_leaf_count(c: WsdCfg) -> int:
    """The step plan's leaf count (static per config: the run tables, DCP 4 and folded-head fields)."""
    from vllm_torchtpu.kernels.experimental.mkb import prologue as pro
    i32 = lambda *s_: jax.ShapeDtypeStruct(s_, I32)  # noqa: E731

    def f(sl, bt, cu, dist, dr, pad, cs, kv0, idx0):
        return pro.prologue(_plan_meta(dict(seq_lens=sl, block_tables=bt, query_start_loc=cu,
                                            request_distribution=dist, dcp_rank=dr, is_padding=pad), c.t, cs),
                            T=c.t, cfg=_plan_cfg(c, kv0, idx0))
    ns = c.t // c.decode_rows  # a pure decode step: decode_rows rows per request
    shp = jax.eval_shape(f, i32(ns), i32(ns, 64), i32(ns + 1), i32(3), i32(1), jax.ShapeDtypeStruct((c.t,), jnp.bool_),
                         jax.ShapeDtypeStruct((c.t, 64), BF16), jax.ShapeDtypeStruct((256, 16, 4, 512), jnp.uint8),
                         jax.ShapeDtypeStruct((256, 17, 4, 128), jnp.uint8))
    return len(jax.tree_util.tree_leaves(shp))


def build_op(mesh, c: WsdCfg, tab, name: str):
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    names = arg_names(c)
    iq, ir = names.index("qkv"), names.index("res")
    na = max(1, len(c.aux_rows))

    def fake(*a):
        q, r = a[iq], a[ir]
        return (q.new_empty(q.shape, dtype=torch.bfloat16), r.new_empty(r.shape, dtype=torch.bfloat16),
                r.new_empty((na,) + tuple(r.shape), dtype=torch.bfloat16))

    spec = P(c.axis)
    return mb._jax_op(name, mesh, call_body(c, tab), names, tuple(spec for _ in names), (spec, spec, P(None, c.axis)),
                      fake, list_names=("plan",) + lists_of(c), over={})


# ------------------------------------------------------------------------------------------------------ arming
def layer_refusal(layer: Any, n: int) -> str | None:
    """Why this decoder layer cannot run in the program (None: it can). The same on every rank."""
    from vllm_torchtpu.layers.adapter import moe_routing, moe_tp_dense
    from vllm_torchtpu.models.minimax_m3 import mega_moe, norm_hoist

    if not getattr(layer, "is_moe_layer", False):
        return "dense layer"
    attn = layer.self_attn
    if getattr(attn, "scale_cache", None) is None or attn.dcp_size != 4 or attn.dcp_kv_heads != 2:
        return "needs the int4 KV caches with DCP 4 (2 KV heads per DCP group)"
    if (getattr(attn, "kv_stack_layer", None) is not None) != bool(envs.TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK):
        return "KV caches not in the TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK layout"
    cfg = tuple(attn.msa_config)
    if abs(float(cfg[0]) - 128 ** -0.5) > 1e-9 or tuple(int(x) for x in cfg[1:]) != (16, 0, 1):
        return f"MSA config {cfg} != (128^-0.5, top-16, init 0, local 1)"
    if getattr(attn, norm_hoist.QK_TABLE, None) is None:
        return "no hoisted q/k norm table (TPU_MINIMAX_M3_NORM_WEIGHT_HOIST)"
    if mega_moe.OP_ATTR in layer.__dict__:
        return "Kernel A layer (TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS)"
    moe = layer.block_sparse_moe
    routed = moe.experts.routed_experts
    if moe_tp_dense.active(routed):
        return "TP-dense copy (TPU_MOE_TP_DENSE_FP4_MAX_TOKENS)"
    if envs.TPU_MOE_TOPK_WEIGHTS_FLOAT32 or moe_routing._ROUTER_TOPK != "rowmax":
        return "routing weights in f32 or sort top-k"
    if moe_routing._SIMULATION_STRATEGY is not None or routed.custom_routing_function is not None:
        return "custom or simulated routing"
    if routed.scoring_func != "sigmoid" or not routed.renormalize or routed.use_grouped_topk:
        return "router is not sigmoid + renormalize"
    if moe.experts.routed_scaling_factor != 1.0:
        return "runner-side routed scale"
    if moe.e_score_correction_bias is None:
        return "no correction bias"
    if getattr(routed, "_perm_table", None) is not None and not getattr(routed, "_perm_router", False):
        return "expert permutation by a per-step gather (router rows not permuted at load)"
    return None


def _rows(name: str, rows: list, base: int, hi=None) -> tuple:
    from vllm_torchtpu.models.minimax_m3.mkb_ws import _fit_rows
    return _fit_rows(name, rows, base, hi)


def arm(inner: Any, layers: list, armed: Any, world: int, t0: float):
    """MODE=ws ATTN_KIND=dcp4: the plan (mkb_backbone.Plan mode "ws", attn_kind dcp4, first = FIRST, sites = the
    program layers) with one op per WS bucket in plan.ws_ops[T], called once per span of plan.ws_cfg["spans"]."""
    from vllm.distributed import get_tp_group

    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.kernels.megablox import gmm_decode_stream as gds
    from vllm_torchtpu.layers.adapter import mkb_layout, moe_redundant
    from vllm_torchtpu.models.minimax_m3 import mega_moe
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb
    from vllm_torchtpu.models.minimax_m3 import mkb_c32_ep, norm_hoist
    from vllm_torchtpu.models.minimax_m3.mkb_ws import _norm_row

    f0 = first()
    prog = layers[f0:]
    total = len(prog)
    per, nl = call_layers(), period_nl()
    if nl % 2 or total % per or per % nl or f0 % 2:
        raise RuntimeError(f"MODE=ws ATTN_KIND=dcp4: {total} program layers ({f0}..{len(layers) - 1}) are not "
                           f"calls of {per} layers in whole {nl}-layer periods (NL even, FIRST even)")
    k_calls = total // per
    if f0 >= 1 and mega_moe.OP_ATTR in layers[f0 - 1].__dict__:
        raise RuntimeError("MODE=ws ATTN_KIND=dcp4: the served layer before the program runs Kernel A (qkvn link)")
    reasons: dict = {}
    for i, ly in enumerate(prog):
        why = layer_refusal(ly, world)
        if why is not None:
            reasons.setdefault(why, []).append(f0 + i)
    if reasons:
        raise RuntimeError(f"MODE=ws ATTN_KIND=dcp4: layers not armable: {reasons}")
    ids = [ly.self_attn.layer_id for ly in prog]
    if ids != list(range(f0, f0 + total)):
        raise RuntimeError(f"MODE=ws ATTN_KIND=dcp4: program layer ids {ids[:3]}... are not {f0}..")
    share = {int(ly.self_attn._scale_page_share(ly.self_attn.layer_id)) for ly in prog}
    if share != {2}:
        raise RuntimeError(f"MODE=ws ATTN_KIND=dcp4: scale page share {share} (the program pairs layers: 2)")
    rows0 = tuple(int(ly.self_attn.scale_row0) for ly in prog[:nl])
    if any(int(ly.self_attn.scale_row0) != rows0[i % nl] for i, ly in enumerate(prog)):
        raise RuntimeError("MODE=ws ATTN_KIND=dcp4: scale rows do not repeat every NL layers")
    # ---- stack rows (row = off + stride * decoder id)
    offs = []
    qk = [_norm_row(ly.self_attn, norm_hoist.QK_TABLE) for ly in prog]
    if not all(qk) or len({k for k, _ in qk}) != 1:
        raise RuntimeError("MODE=ws ATTN_KIND=dcp4: q/k tables are not one norm_hoist stack "
                           "(TPU_MINIMAX_M3_NORM_STACK)")
    offs.append(_rows("qkt", [r for _, r in qk], f0))
    post = [_norm_row(ly.post_attention_layernorm, norm_hoist._WEIGHT) for ly in prog]
    pre_next = [_norm_row(ly.input_layernorm, norm_hoist._WEIGHT) for ly in prog[1:]]
    if not all(post + pre_next) or len({k for k, _ in post + pre_next}) != 1:
        raise RuntimeError("MODE=ws ATTN_KIND=dcp4: post-attention / input norms are not one norm_hoist stack")
    offs.append(_rows("nw", [r for _, r in post], f0))
    own_last = _norm_row(prog[-1].input_layernorm, norm_hoist._WEIGHT)[1]
    offs.append(_rows("nw2", [r for _, r in pre_next], f0, hi=own_last))
    if envs.TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS.strip():
        raise RuntimeError("MODE=ws ATTN_KIND=dcp4 reads the per-layer linears in place: unset "
                           "TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS (its MKB-only copies cost HBM)")
    for grp in ("ep_gate", "ep_bias", *mkb_layout.EP_GROUPS):
        if not mkb_layout.has(grp):
            raise RuntimeError(f"MODE=ws ATTN_KIND=dcp4: mkb_layout stack {grp} missing (RESTACK=1)")
    all_row = {id(ly): i for i, ly in enumerate(layers)}
    moe_row = {id(ly): i for i, ly in enumerate(ly_ for ly_ in layers if getattr(ly_, "is_moe_layer", False))}
    dec = [all_row[id(ly)] for ly in prog]
    moe = [moe_row[id(ly)] for ly in prog]
    del dec
    for nm in ("gate", "bias"):
        offs.append(_rows(nm, moe, f0))
    routed = [ly.block_sparse_moe.experts.routed_experts for ly in prog]
    ep_rows = [mkb_layout.ep_row(r) for r in routed]
    if ep_rows != moe:
        raise RuntimeError("MODE=ws ATTN_KIND=dcp4: EP stack rows != MoE order (the moves copy's rows)")
    offs.append(_rows("w13", ep_rows, f0))
    e_, local, groups = mkb_c32_ep.layer_geom(prog[0], world)
    num_moves = 0
    if groups != local:
        if not mkb_layout.has("ep_rx_moves"):
            raise RuntimeError("MODE=ws ATTN_KIND=dcp4: redundant experts without the ep_rx_moves copy")
        num_moves = int(mkb_layout.stack("ep_rx_moves").shape[1]) // 2
    tp_rank = int(get_tp_group().rank_in_group)
    start = getattr(routed[0], "_experts_start", None)
    if start is not None and int(start) != tp_rank * groups:  # kernel start_s = rank * slots (groups = local + replicas)
        raise RuntimeError(f"MODE=ws ATTN_KIND=dcp4: experts_start {int(start)} != rank {tp_rank} x {groups} slots")
    rank_t = pallas_all_reduce.armed_rank(get_tp_group().ranks)
    if rank_t is None:
        raise RuntimeError("MODE=ws ATTN_KIND=dcp4: the Pallas TP all-reduce is not armed on a rank-ordered mesh")
    fm = forms()
    buckets = mb.ws_buckets()
    if bad := form_refusals(fm, buckets, num_moves):
        raise RuntimeError("; ".join(bad))
    tab = None
    if any(fm[b].ar.startswith("rh_") for b in buckets):
        tab = pallas_all_reduce._rh_table(armed.mesh, world)
    if any(fm[b].ar.startswith("hier_") for b in buckets):
        raise RuntimeError("MODE=ws ATTN_KIND=dcp4: hier AR forms are not armed (rh_* or flat)")
    aux_all = set(getattr(inner, "aux_hidden_state_layers", ()) or ())
    spans = [tuple(range(f0 + k * per, f0 + (k + 1) * per)) for k in range(k_calls)]
    aux = tuple(a - 1 for a in sorted(aux_all) if f0 <= a - 1 < f0 + total)
    spec = gds.parse_spec(envs.TPU_GMM_V2_DECODE_STREAM)
    ly0 = prog[0]
    sites = []
    for i, ly in enumerate(prog):
        nxt = layers[f0 + i + 1] if f0 + i + 1 < len(layers) else ly
        sites.append(mb.LayerSite(f0 + i, ly, "ep", int(ly.self_attn.scale_row0), ep_rows[i], nxt, ()))
    plan = mb.Plan(first=f0, sites=sites, mesh=armed.mesh, axis=armed.mesh.axis_names[0], n=world, mode="ws",
                   stack=(), aux=tuple(sorted(aux_all)), attn_kind=KIND)
    plan.tp_rank = rank_t
    kvs = bool(envs.TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK)
    base = dict(kvs=kvs, axis=plan.axis, n=world, layers=per, nl=nl, rows0=rows0, offs=tuple(offs), num_experts=e_,
                local=local, groups=groups, num_moves=num_moves, refine=int(moe_redundant.MOVES_REFINE),
                skip_padded=bool(envs.TPU_MOE_NVFP4_SKIP_PADDED and envs.TPU_MOE_SKIP_PADDED_TOKENS),
                chunk=int(spec[0]) if spec else 1536, routed_scale=float(routed[0].routed_scaling_factor),
                eps=float(ly0.post_attention_layernorm.variance_epsilon), topk=int(ly0.self_attn.msa_config[1]),
                decode_rows=int(ly0.self_attn.decode_rows), h=int(ly0.post_attention_layernorm.weight.shape[0]))
    pro_ops = {}  # T -> the step prologue op (once per step, shared by the calls)
    for b in buckets:  # one program per T, called once per span (base operand)
        cb = WsdCfg(t=b, base=f0, aux_rows=aux, form=fm[b], **base)
        plan.ws_ops[b] = build_op(plan.mesh, cb, tab, f"pallas::minimax_m3_mkb_wsd_t{b}")
        pro_ops[b] = build_prologue_op(plan.mesh, cb, plan_leaf_count(cb),
                                                             f"pallas::minimax_m3_mkb_wsd_prologue_t{b}")
    plan.ws_cfg = {"first": f0, "layers": total, "spans": tuple(spans), "aux": aux, "moe": "ep", "kind": KIND,
                   "num_moves": num_moves, "prologue_ops": pro_ops, "kvs": kvs}
    logger.warning("[mkb] MODE=ws ATTN_KIND=dcp4: layers %d..%d in %d calls of %d (periods of %d, one program) per "
                   "T %s, aux "
                   "after %s, EP %d experts / %d local / %d slots, %d moves, forms %s; armed in %.1f s", f0,
                   f0 + total - 1, k_calls, per, nl, list(buckets), aux, e_, local, groups, num_moves,
                   {b: dataclasses.astuple(fm[b]) for b in buckets}, time.perf_counter() - t0)
    return plan


def form_refusals(fm: Mapping[int, WsdForm], buckets, num_moves: int) -> list[str]:
    out = []
    for b in buckets:
        f = fm.get(b)
        if f is None:
            out.append(f"MODE=ws ATTN_KIND=dcp4: WS bucket {b} has no form ({FORM_ENV}; forms {sorted(fm)})")
            continue
        if num_moves and 0 < f.rc < b:
            out.append(f"MODE=ws ATTN_KIND=dcp4: T{b} routed row chunk {f.rc} with replica moves (one chunk needed: "
                       f"{FORM_ENV}={b}=rc0)")
        if "o" in f.ka.split("+"):
            out.append(f"MODE=ws ATTN_KIND=dcp4: T{b} Kernel A phase layout {f.ka!r} has o (the program holds it)")
        if b % 16:
            out.append(f"MODE=ws ATTN_KIND=dcp4: T{b} is not whole 16-row tiles (the fp4 write)")
        if f.mb and (f.mb % 16 or f.mb > 128):
            out.append(f"MODE=ws ATTN_KIND=dcp4: T{b} stream max bucket mb{f.mb} (a multiple of 16, at most 128)")
    return out


# ------------------------------------------------------------------------------------------------------ forward
def stack_operands(inner: Any, plan: Any) -> list:
    """The program's stack operands (STACKS + moves + NXT order), the same for every call and bucket."""
    from vllm_torchtpu.layers.adapter import mkb_layout
    from vllm_torchtpu.models.minimax_m3 import norm_hoist
    from vllm_torchtpu.models.minimax_m3.mkb_ws import _norm_row

    ly0 = inner.layers[plan.first]
    S = mkb_layout._STACKS
    qk_key = _norm_row(ly0.self_attn, norm_hoist.QK_TABLE)[0]
    n_key = _norm_row(ly0.post_attention_layernorm, norm_hoist._WEIGHT)[0]
    w13, w2e, s13, s2e = mkb_layout.ep_operands(ly0.block_sparse_moe.experts.routed_experts)
    moves = [S["ep_rx_moves"]] if plan.ws_cfg["num_moves"] else []
    return [norm_hoist._STACKS[qk_key], norm_hoist._STACKS[n_key], S["ep_bias"], S["ep_gate"], w13, s13, w2e, s2e,
            *moves]


def call_operands(inner: Any, plan: Any, span: tuple) -> list:
    """A call's per-layer operands in arg order: lists_of(cfg) (per layer of the span), then under KV_STACK the kv /
    index / scale stacks (one tensor each, every layer's row)."""
    d = dict(zip(LISTS, cache_lists(inner, span, stacks=plan.ws_cfg.get("kvs", False))))
    if not plan.ws_cfg.get("kvs", False):
        return [d[n] for n in LISTS]
    a0 = inner.layers[span[0]].self_attn
    return ([d[n] for n in LISTS if n not in CACHES]
            + [a0.kv_cache.kv_cache, a0.index_cache.kv_cache, a0.scale_cache.kv_cache])


def cache_lists(inner: Any, span: tuple, stacks: bool = False) -> tuple:
    """The LISTS operands of a call's layers: kv, idx, scale page (the pair owners, layers span[0] + 2 i), o_proj
    weight / f32 scale, shared expert gate_up / down weight and scale, and the next layer's qkv weight / scale (the
    model's last layer: its own, the stand-in the program's last qkv is)."""
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    ats = [inner.layers[i].self_attn for i in span]
    sc = []
    for k in range(0, 0 if stacks else len(ats), 2):
        a, b = ats[k].scale_cache.kv_cache, ats[k + 1].scale_cache.kv_cache
        if a is not b and (a.data_ptr() != b.data_ptr() if a.device.type != "meta" else False):
            raise RuntimeError(f"MODE=ws ATTN_KIND=dcp4: layers {span[k]} / {span[k + 1]} do not share a scale page "
                               "array")
        sc.append(a)
    sh = [inner.layers[i].block_sparse_moe.shared_experts for i in span]
    last = len(inner.layers) - 1
    nq = [inner.layers[min(i + 1, last)].self_attn.qkv_proj for i in span]
    return ([a.kv_cache.kv_cache for a in ats], [a.index_cache.kv_cache for a in ats], sc,
            [a.o_proj.weight for a in ats], [mb._f32(a.o_proj, "weight_scale") for a in ats],
            [x.gate_up_proj.weight for x in sh], [x.gate_up_proj.weight_scale for x in sh],
            [x.down_proj.weight for x in sh], [x.down_proj.weight_scale for x in sh],
            [x.weight for x in nq], [x.weight_scale for x in nq])


def forward(inner: Any, plan: Any, positions: torch.Tensor, hidden_states: torch.Tensor,
            residual: torch.Tensor | None, aux_hidden_states: list) -> torch.Tensor:
    """Layers plan.first.. of a WS step: the served front of the first program layer (input norm, qkv), the calls,
    the aux hidden states, the final norm."""
    from vllm.forward_context import get_forward_context

    from vllm_torchtpu.models.minimax_m3 import mega_moe
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    f0 = plan.ws_cfg["first"]
    t = hidden_states.shape[0]
    qkv, res = mb._front(inner.layers[f0], hidden_states, residual, t)
    attn0 = inner.layers[f0].self_attn
    md = get_forward_context().attn_metadata[attn0.kv_cache.prefix]
    # the step's rotary rows, once (the ops read rows 0..T-1; prologue's take at positions, mode clip)
    cache = attn0.rotary_emb._match_cos_sin_cache_dtype(qkv)
    cos_sin = cache.index_select(0, positions.reshape(-1).to(torch.int32).clamp(0, cache.shape[0] - 1))
    pad = mega_moe._padding(t, positions.device)
    # the ops by window (bound comparisons): plan.ws_ops[t] would hash the symbolic T and pin the token dim
    op, pro_op = None, None
    for (lo, hi), b in zip(mb.ws_windows(), mb.ws_buckets()):
        if lo < t < hi:
            op, pro_op = plan.ws_ops[b], plan.ws_cfg["prologue_ops"][b]
    kv0 = attn0.kv_cache.kv_cache
    leaves = list(pro_op(md.seq_lens, md.block_tables, md.query_start_loc, md.request_distribution, attn0.dcp_rank,
                         cos_sin, pad, kv0, attn0.index_cache.kv_cache))
    meta = [md.seq_lens, md.block_tables, md.query_start_loc, md.request_distribution, attn0.dcp_rank, pad,
            plan.tp_rank, leaves]
    stacks = stack_operands(inner, plan)
    rows = plan.ws_cfg["aux"]
    for span in plan.ws_cfg["spans"]:
        base = torch.full((1,), span[0], dtype=torch.int32, device=qkv.device)
        qkv, res, aux = op(*meta, base, qkv, res, *call_operands(inner, plan, span), *stacks)
        for j, r in enumerate(rows):  # this call's aux rows (the other rows of its aux output are unwritten)
            if r in span:
                aux_hidden_states.append(aux[j])
    # the last call's qkv is a stand-in (its next layer is itself); the stream is the residual
    return inner.norm(res)


def operands_of(inner: Any, plan: Any) -> list:
    """Every module-state tensor the call ops read (anchor-coverage check, after the KV caches are bound)."""
    out = list(stack_operands(inner, plan))
    for span in plan.ws_cfg["spans"]:
        for x in call_operands(inner, plan, span):
            out += x if isinstance(x, list) else [x]
    return out


def env_refusals(env: Mapping[str, str], args: str | None = None) -> list[str]:
    """MODE=ws ATTN_KIND=dcp4 env prerequisites (mkb_backbone.env_refusals' dcp4 branch)."""
    out = []

    def on(name):
        return (env.get(name, "") or "0").strip().lower() not in ("0", "false", "off", "no", "")

    if not on("TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE"):
        out.append("MODE=ws ATTN_KIND=dcp4 needs TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE=1 (the layer scores the "
                   "indexer's small class only)")
    if (env.get("TPU_MINIMAX_M3_MK_BACKBONE_RESTACK", "1") or "1").strip().lower() in ("0", "false", "off", "no"):
        out.append("MODE=ws ATTN_KIND=dcp4 needs TPU_MINIMAX_M3_MK_BACKBONE_RESTACK=1 (the EP expert stacks)")
    if (env.get("TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS", "") or "").strip():
        out.append("MODE=ws ATTN_KIND=dcp4 reads the per-layer linears in place: unset "
                   "TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS (its MKB-only copies cost HBM)")
    if on("TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK"):
        offload = (env.get("KV_OFFLOADING", "none") or "none").strip().lower() != "none" or on("KV_OFFLOAD") or (
            args is not None and ("kv-transfer-config" in args or "KV_OFFLOAD=true" in args))
        if offload and not on("TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK_OFFLOAD"):
            out.append("MODE=ws ATTN_KIND=dcp4 with KV_STACK and KV offload needs "
                       "TPU_MINIMAX_M3_MK_BACKBONE_KV_STACK_OFFLOAD=1")
        if offload and int(env.get("TPU_RAIDEN_STAGING_BLOCKS", "0") or 0) <= 0:
            out.append("MODE=ws ATTN_KIND=dcp4 with KV_STACK and KV offload needs TPU_RAIDEN_STAGING_BLOCKS > 0 "
                       "(staging rows)")
        if offload and not on("TPU_RAIDEN_STAGING_DMA"):
            out.append("MODE=ws ATTN_KIND=dcp4 with KV_STACK and KV offload needs TPU_RAIDEN_STAGING_DMA=1")
    if not on("TPU_SHAPE_VARIANTS_STRICT_KEY"):
        out.append("MODE=ws ATTN_KIND=dcp4 needs TPU_SHAPE_VARIANTS_STRICT_KEY=1 (each WS bucket a trace of its own)")
    if not on("TPU_MINIMAX_M3_NORM_STACK"):
        out.append("MODE=ws ATTN_KIND=dcp4 needs TPU_MINIMAX_M3_NORM_STACK=1 (q/k tables and norms as stacks)")
    if (env.get("TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS", "") or "0") != "0":
        out.append("MODE=ws ATTN_KIND=dcp4 has no Kernel A layers: unset TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS")
    if env.get("TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV", ""):
        out.append("MODE=ws ATTN_KIND=dcp4 runs the served kernels: unset TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV")
    if env.get("TPU_MINIMAX_M3_MK_WS_PAD", ""):
        out.append("MODE=ws ATTN_KIND=dcp4: no TPU_MINIMAX_M3_MK_WS_PAD")
    if not on("TPU_MINIMAX_M3_MSA_DECODE_ONE_CALL") or not on("TPU_MINIMAX_M3_MSA_DECODE_WORK_LIST_KERNEL"):
        out.append("MODE=ws ATTN_KIND=dcp4 needs TPU_MINIMAX_M3_MSA_DECODE_ONE_CALL=1 and _WORK_LIST_KERNEL=1")
    try:
        lo = int(env.get("TPU_MINIMAX_M3_MK_BACKBONE_MIN_TOKENS", "0") or 0)
        hi = int(env.get("TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS", "32") or 32)
        buckets = sorted(int(x) for x in str(env.get("TPU_MINIMAX_M3_MK_WS_BUCKETS", "32,64,96")).replace(
            "+", ",").split(",") if x.strip())
        fm = forms(env.get(FORM_ENV, ""))
    except (ValueError, TypeError) as e:
        return out + [f"MODE=ws ATTN_KIND=dcp4: bad MIN / MAX_TOKENS / WS_BUCKETS / {FORM_ENV} ({e})"]
    redundant = (env.get("VLLM_TPU_MOE_REDUNDANT_EXPERTS", "") or "0").strip() not in ("0", "")
    out += form_refusals(fm, buckets, 1 if redundant else 0)
    bad = [b for b in buckets if not max(lo, 1) <= b <= hi]
    if bad:
        out.append(f"MODE=ws ATTN_KIND=dcp4: WS buckets {bad} outside MIN..MAX_TOKENS {lo}..{hi}")
    if hi > 512:
        out.append("MODE=ws ATTN_KIND=dcp4: MAX_TOKENS <= 512 (dcp4_stage.MAX_TOKENS)")
    if args is not None:
        import re

        if not re.search(r"int4_per_token_head", args):
            out.append("MODE=ws ATTN_KIND=dcp4 needs the int4_per_token_head KV cache")
        if not re.search(r"decode[-_]context[-_]parallel[-_]size[= ]+4\b", args):
            out.append("MODE=ws ATTN_KIND=dcp4 needs --decode-context-parallel-size=4")
    return out
