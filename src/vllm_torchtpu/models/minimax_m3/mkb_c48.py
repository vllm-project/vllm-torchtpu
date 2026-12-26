# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_BACKBONE with ATTN_KIND=dcp4 (MODE=full; c48 / c56 decode, DCP 4, TP 8, int4 KV): every MoE layer
from the first one runs as one MKB call per group of NL layers (mkb.dcp4_layer.layers_dcp4: per layer the DCP 4
attention + o_proj, the EP MoE block on the o_proj partial, the next layer's qkv in the served form), the layers
before it stay served. One jax_op per group shape; each call computes the step's layer-invariant tables itself
(mkb.prologue, DCP 4) from the step metadata.

Steps the plan does not take run served: T outside MIN..MAX_TOKENS (mkb_backbone.select), prefill-like steps, and any
step holding a request of more than dcp4_layer.LARGE_Q_BOUND query rows (the indexer's large class, which the layer
does not score): TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE=1 is required, and mkb_backbone.large_q_bound gives the runner
that bound for this plan (the step runs at the served bucket above MAX_TOKENS).

The EP block per bucket (a static lookup on T inside the op: vLLM traces T dynamic, the jax op sees it concrete):
TPU_MINIMAX_M3_MK_BACKBONE_DCP4_FORM "<T>=<ar>:s<slots>:rc<rows>:ka=<knobs>;..." over DEFAULT_FORMS (KA scope o+y up to
T192, o+a+y above; 2 stream slots at T256 / T288 and at T192 with NL >= 2 so every bucket fits 60 MiB of VMEM: AOT in
c48full/S6.md); EP scope MKB_EP_SCOPE (default x+a+g+r+p+k), overlap a+b2+d, qkvn weight late.
"""

import dataclasses
import logging
import os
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
# per bucket: (ar form, stream slots for NL = 1, slots for NL >= 2, routed row chunk (0 = one chunk), KA scope)
DEFAULT_FORMS = {
    96: ("rh_bf16@4", 3, 3, 96, "o+y"),
    128: ("rh_bf16@4", 3, 3, 0, "o+y"),
    192: ("rh_bf16@4", 3, 2, 96, "o+y"),
    256: ("rh_bf16@4", 2, 2, 128, "o+a+y"),
    288: ("rh_bf16@4", 2, 2, 96, "o+a+y"),
}
META = ("seq_lens", "block_tables", "query_start_loc", "request_distribution", "positions", "dcp_rank",
        "cos_sin_cache", "is_padding", "tp_rank")
# tp_rank: this rank on the rank-ordered TP mesh (pallas_all_reduce.armed_rank, i32 [1, 1]) as an operand: a
# lax.axis_index in the op body outside a kernel lowers to an HLO partition-id, which the served GSPMD graph cannot
# partition (XLA "partitionId instruction is not supported for SPMD partitioning")
PER = ("qk_tab", "kv", "idx", "sc", "o_w", "o_s", "norm_w", "gate_w", "bias", "sh_w1", "sh_s1", "sh_w2", "sh_s2",
       "w13", "s13", "w2", "s2", "nw2", "wq", "sq")


@dataclasses.dataclass(frozen=True)
class Form:
    ar: str
    slots: int
    rc: int
    ka: str


def forms(spec: str | None = None, nl: int = 1) -> dict:
    """{T: Form}: DEFAULT_FORMS for this NL with TPU_MINIMAX_M3_MK_BACKBONE_DCP4_FORM entries on top
    ("96=rh_bf16@4:s3:rc96:ka=o+y;192=...": each field optional)."""
    out = {t: Form(ar, s1 if nl <= 1 else s2, rc, ka) for t, (ar, s1, s2, rc, ka) in DEFAULT_FORMS.items()}
    spec = os.environ.get("TPU_MINIMAX_M3_MK_BACKBONE_DCP4_FORM", "") if spec is None else spec
    for item in filter(None, (x.strip() for x in spec.split(";"))):
        t, _, rest = item.partition("=")
        t = int(t)
        f = out.get(t, Form("rh_bf16@4", 3, 0, "o+y"))
        kw = dataclasses.asdict(f)
        for fld in filter(None, rest.split(":")):
            if fld.startswith("s") and fld[1:].isdigit():
                kw["slots"] = int(fld[1:])
            elif fld.startswith("rc") and fld[2:].isdigit():
                kw["rc"] = int(fld[2:])
            elif fld.startswith("ka="):
                kw["ka"] = fld[3:]
            else:
                kw["ar"] = fld
        out[t] = Form(**kw)
    return out


@dataclasses.dataclass(frozen=True)
class C48Cfg:
    """The statics of one group op (the rest comes from the operands' shapes)."""
    axis: str
    n: int
    row0s: tuple          # per layer of the group: its static scale row0
    num_experts: int
    local: int
    topk_e: int
    routed_scale: float
    eps: float
    skip_padded: bool
    chunk: int
    forms: tuple          # ((T, Form), ...)
    topk: int = 16
    decode_rows: int = 8
    h: int = 6144
    scope: str = EP_SCOPE
    interpret: bool = False


def group_body(c: C48Cfg, tabs: Mapping[str, Any] | None = None):
    """The per-rank body: META + qkv, res + the list of len(row0s) x PER -> (next qkv [T, Nq], next residual [T, H])."""
    from vllm_torchtpu.kernels.experimental.mkb import dcp4_layer, layer
    from vllm_torchtpu.kernels.experimental.mkb import prologue as pro

    fm = dict(c.forms)
    tabs = dict(tabs or {})
    nl = len(c.row0s)

    def body(sl, bt, cu, dist, positions, dr, csc, is_padding, tp_rank, qkv, res, flat):
        flat = list(flat)
        t = int(qkv.shape[0])
        if t not in fm:
            raise ValueError(f"mkb dcp4 op traced at T={t}: no form (buckets {sorted(fm)})")
        f = fm[t]
        per = [dict(zip(PER, flat[i * len(PER):(i + 1) * len(PER)])) for i in range(nl)]
        me = (lax.axis_index(c.axis) if c.interpret else tp_rank).reshape(1).astype(I32)
        dcp_rank = dr.reshape(-1)[:1].astype(I32)
        cfg = pro.PrologueCfg(kv_cache=per[0]["kv"], index_cache=per[0]["idx"], dcp=4, topk=c.topk,
                              decode_rows=c.decode_rows, dcp4=True, index_heads=2)
        m = pro.StepMeta(seq_lens=sl, block_tables=bt, query_start_loc=cu, request_distribution=dist,
                         positions=positions, dcp_rank=dcp_rank, cos_sin_cache=csc, is_padding=is_padding)
        plan = pro.prologue(m, T=t, cfg=cfg)
        valid = jnp.sum(jnp.logical_not(is_padding.reshape(-1)[:t]).astype(I32))
        tab = None
        if f.ar != "flat":
            tab = tabs.get("hier" if f.ar.startswith("hier_") else "rh")
            if tab is None:
                raise ValueError(f"mkb dcp4 op T={t}: AR form {f.ar} has no layout table (not armed)")
        geom = dcp4_layer.Dcp4Geom(t=t, h=c.h)

        def args(i, qkv_i, res_i):
            p = per[i]
            tail = dcp4_layer.ep_tail(
                t, res_i, p["norm_w"], p["gate_w"], p["bias"], p["sh_w1"], p["sh_s1"], p["sh_w2"], p["sh_s2"],
                p["w13"][None], p["s13"][None], p["w2"][None], p["s2"][None], jnp.zeros((), I32),
                (p["nw2"], p["wq"], p["sq"]), n=c.n, rank_axis=c.axis, num_experts=c.num_experts, local=c.local,
                topk=c.topk_e, routed_scale=c.routed_scale, eps=c.eps, chunk=c.chunk, slots=f.slots,
                skip_padded=c.skip_padded, valid=valid, ar=f.ar, ar_tab=tab, interpret=c.interpret, overlap=OVERLAP,
                scope=c.scope, row_chunk=f.rc if 0 < f.rc < t else None, ka_scope=f.ka, qkvn_late=True)
            return dict(plan=plan, meta=(sl, bt, cu), qkv=qkv_i, cos_sin=plan.cos_sin, qk_tab=p["qk_tab"],
                        kv=p["kv"], idx=p["idx"], sc=p["sc"], o_w=p["o_w"], o_s=p["o_s"], me=me, dcp_rank=dcp_rank,
                        row0=c.row0s[i], tail=tail)

        if nl == 1:
            q2, r2, *_ = layer.layers_call(geom, 1, moe=layer.ATTN_DCP4, interpret=c.interpret,
                                           dcp4=args(0, qkv, res))
        else:
            q2, r2, *_ = dcp4_layer.layers_dcp4([args(i, qkv, res) for i in range(nl)], geom=geom,
                                                interpret=c.interpret)
        return q2, r2

    return body


def build_op(mesh, c: C48Cfg, tabs: Mapping[str, Any], name: str):
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    # the per-layer operands as one list argument (a torch op schema takes at most 64 arguments)
    names = META + ("qkv", "res", "flat")
    specs = tuple(P(c.axis) for _ in names)

    def fake(*a):
        qkv, res = a[len(META)], a[len(META) + 1]
        return torch.empty_like(qkv), torch.empty_like(res)

    return mb._jax_op(name, mesh, group_body(c, tabs), names, specs, (P(c.axis), P(c.axis)), fake,
                      list_names=("flat",), over={})


# ------------------------------------------------------------------------------------------------------ arming
def layer_refusal(layer: Any, n: int) -> str | None:
    """Why this decoder layer cannot run in the dcp4 plan (None: it can). The same on every rank."""
    from vllm_torchtpu.layers.adapter import moe_redundant, moe_routing, moe_tp_dense
    from vllm_torchtpu.models.minimax_m3 import mega_moe, mkb_c32_ep, norm_hoist

    if not getattr(layer, "is_moe_layer", False):
        return "dense layer"
    attn = layer.self_attn
    if getattr(attn, "scale_cache", None) is None or attn.dcp_size != 4 or attn.dcp_kv_heads != 2:
        return "needs the int4 KV caches with DCP 4 (2 KV heads per DCP group)"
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
    if moe_redundant.served_table(routed) is not None:
        return "redundant experts (the dcp4 plan has no replica moves)"
    if getattr(routed, "w13_weight", None) is None:
        return "no per-layer expert weights (TPU_MINIMAX_M3_MK_BACKBONE_RESTACK must be 0)"
    for lin in (moe.shared_experts.gate_up_proj, moe.shared_experts.down_proj):
        s = getattr(lin, "weight_scale", None)
        if lin.weight.dtype != torch.float8_e4m3fn or s is None or s.dim() != 1:
            return "shared expert linears are not e4m3 per-channel"
    if norm_hoist.hoisted_weight(layer.post_attention_layernorm) is None:
        return "post-attention norm not hoisted (TPU_MINIMAX_M3_NORM_WEIGHT_HOIST)"
    g = mega_moe.router_weight(moe)
    if g.dim() != 2 or int(g.shape[0]) % n:
        return f"router weight {tuple(g.shape)} over {n} ranks"
    del mkb_c32_ep
    return None


def groups(sites: list, aux: set, nl: int) -> list:
    """Consecutive sites in groups of up to nl, a group ending where an aux hidden state is read (after the layer)."""
    out, cur = [], []
    for s in sites:
        cur.append(s)
        if len(cur) == nl or (s.idx + 1) in aux:
            out.append(tuple(cur))
            cur = []
    if cur:
        out.append(tuple(cur))
    return out


def group_nl() -> int:
    """TPU_MINIMAX_M3_MK_BACKBONE_NL (layers per call; one value for every bucket: the trace's T is dynamic)."""
    return max(1, int(envs.TPU_MINIMAX_M3_MK_BACKBONE_NL))


def arm(inner: Any, layers: list, armed: Any, world: int, t0: float):
    """MODE=full ATTN_KIND=dcp4: the plan of the MoE layers from the first one (mkb_backbone.Plan with attn_kind dcp4,
    groups = site tuples, one op per distinct group config)."""
    import time

    from vllm.distributed import get_tp_group

    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.kernels.megablox import gmm_decode_stream as gds
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb
    from vllm_torchtpu.models.minimax_m3 import mkb_c32_ep

    moe_idx = [i for i, ly in enumerate(layers) if getattr(ly, "is_moe_layer", False)]
    if not moe_idx:
        raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE ATTN_KIND=dcp4: no MoE layer")
    first = moe_idx[0]
    reasons = {}
    for i in range(first, len(layers)):
        why = layer_refusal(layers[i], world)
        if why is not None:
            reasons.setdefault(why, []).append(i)
    if reasons:
        raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE ATTN_KIND=dcp4: layers not armable: {reasons}")
    nl = group_nl()
    fm = forms(nl=nl)
    lo, hi = mb.MIN_TOKENS, mb.MAX_TOKENS
    buckets = [t for t in fm if max(lo, 1) <= t <= hi]
    if not buckets:
        raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE ATTN_KIND=dcp4: no DCP4 form bucket in MIN..MAX_TOKENS "
                           f"{lo}..{hi} (forms {sorted(fm)})")
    if bad := bucket_refusals(mkb_c32_ep._paddings(), lo, hi, nl):
        raise RuntimeError("; ".join(bad))
    tabs = {}
    if any(f.ar.startswith("hier_") for f in fm.values()):
        tabs["hier"] = pallas_all_reduce._hier_table(armed.mesh, world, 0)
    if any(f.ar.startswith("rh_") for f in fm.values()):
        tabs["rh"] = pallas_all_reduce._rh_table(armed.mesh, world)
    tp_rank = int(get_tp_group().rank_in_group)
    rank_t = pallas_all_reduce.armed_rank(get_tp_group().ranks)
    if rank_t is None:
        raise RuntimeError("ATTN_KIND=dcp4: the Pallas TP all-reduce is not armed on a rank-ordered mesh (the layer op "
                           "reads this rank from pallas_all_reduce.armed_rank)")
    aux = set(getattr(inner, "aux_hidden_state_layers", ()) or ())
    sites = []
    for i in range(first, len(layers)):
        ly = layers[i]
        nxt = layers[i + 1] if i + 1 < len(layers) else ly
        sites.append(mb.LayerSite(i, ly, "ep", int(ly.self_attn.scale_row0), 0, nxt, ()))
        mkb_c32_ep.persist_f32_scales(ly)
        # the bf16 router copy: without it the served T128 / T192 calls went 0.3-0.5 MiB over the 60 MiB cap
        mkb_c32_ep.persist_bf16_router(ly)
    ly0 = layers[first]
    moe = ly0.block_sparse_moe
    routed = moe.experts.routed_experts
    e = int(moe.gate.weight.shape[0])
    local = e // world
    start = getattr(routed, "_experts_start", None)
    if start is not None and int(start) != tp_rank * local:
        raise RuntimeError(f"ATTN_KIND=dcp4: experts_start {int(start)} != rank {tp_rank} x {local} (the op takes rank x "
                           "local from its mesh index)")
    spec = gds.parse_spec(envs.TPU_GMM_V2_DECODE_STREAM)
    plan = mb.Plan(first=first, sites=sites, mesh=armed.mesh, axis=armed.mesh.axis_names[0], n=world, mode="full",
                   stack=(), aux=tuple(sorted(aux)), attn_kind=KIND)
    plan.tp_rank = rank_t
    base = dict(axis=plan.axis, n=world, num_experts=e, local=local,
                topk_e=int(getattr(routed, "top_k", 4)), routed_scale=float(routed.routed_scaling_factor),
                eps=float(ly0.post_attention_layernorm.variance_epsilon),
                skip_padded=bool(envs.TPU_MOE_NVFP4_SKIP_PADDED and envs.TPU_MOE_SKIP_PADDED_TOKENS),
                chunk=int(spec[0]) if spec else 1536, forms=tuple(sorted(fm.items())),
                topk=int(ly0.self_attn.msa_config[1]), decode_rows=int(ly0.self_attn.decode_rows),
                h=int(ly0.post_attention_layernorm.weight.shape[0]),
                scope=os.environ.get("MKB_EP_SCOPE", "") or EP_SCOPE)
    plan.groups = groups(sites, aux, nl)
    for g in plan.groups:
        c = C48Cfg(row0s=tuple(s.row0 for s in g), **base)
        key = (KIND, c)
        if key not in plan.ops:
            plan.ops[key] = build_op(plan.mesh, c, tabs, f"pallas::minimax_m3_mkb_dcp4_{len(plan.ops)}")
    plan.ep_by_attn = {}  # (not the c32 EP op)
    logger.warning("[mkb] TPU_MINIMAX_M3_MK_BACKBONE=1 mode full ATTN_KIND=dcp4: layers %d..%d in %d calls of <= %d "
                   "layers, %d compiled variants, buckets %s (forms %s); armed in %.1f s", first, len(layers) - 1,
                   len(plan.groups), nl, len(plan.ops), buckets,
                   {t: (f.ar, f.slots, f.rc, f.ka) for t, f in fm.items() if t in buckets},
                   time.perf_counter() - t0)
    return plan


def bucket_refusals(paddings, lo: int, hi: int, nl: int) -> list[str]:
    """The compile buckets in MIN..MAX_TOKENS without a DCP4 form (the op raises when traced there)."""
    fm = forms(nl=nl)
    miss = sorted(int(p) for p in paddings if max(lo, 1) <= int(p) <= hi and int(p) not in fm)
    return [f"ATTN_KIND=dcp4: compile buckets {miss} in MIN..MAX_TOKENS {lo}..{hi} have no DCP4 form "
            f"(TPU_MINIMAX_M3_MK_BACKBONE_DCP4_FORM; forms {sorted(fm)})"] if miss else []


def group_key(plan: Any, g: tuple) -> tuple:
    return next(k for k in plan.ops if k[0] == KIND and k[1].row0s == tuple(s.row0 for s in g))


def site_operands(s: Any) -> list:
    """One site's PER operands (module state, in PER order)."""
    from vllm_torchtpu.models.minimax_m3 import mega_moe, mkb_c32_ep, norm_hoist
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    ly, attn = s.layer, s.layer.self_attn
    moe = ly.block_sparse_moe
    routed = moe.experts.routed_experts
    gu, dn = moe.shared_experts.gate_up_proj, moe.shared_experts.down_proj
    nn2, lin = s.nxt.input_layernorm, s.nxt.self_attn.qkv_proj
    return [norm_hoist._stacked(attn, norm_hoist.QK_TABLE), attn.kv_cache.kv_cache, attn.index_cache.kv_cache,
            attn.scale_cache.kv_cache, attn.o_proj.weight, mb._f32(attn.o_proj, "weight_scale"),
            norm_hoist.hoisted_weight(ly.post_attention_layernorm), mega_moe.router_weight(moe),
            moe.e_score_correction_bias, gu.weight, mkb_c32_ep.shared_scale(gu), dn.weight,
            mkb_c32_ep.shared_scale(dn), routed.w13_weight, routed.w13_weight_scale, routed.w2_weight,
            routed.w2_weight_scale, norm_hoist.hoisted_weight(nn2), lin.weight, lin.weight_scale]


def forward(inner: Any, plan: Any, positions: torch.Tensor, hidden_states: torch.Tensor,
            residual: torch.Tensor | None, aux_hidden_states: list) -> torch.Tensor:
    """Layers plan.first.. of a decode step: the served front of the first MKB layer (input norm, qkv), then the group
    calls; returns the model's final normed hidden states."""
    from vllm.forward_context import get_forward_context

    from vllm_torchtpu.models.minimax_m3 import mega_moe
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    s0 = plan.sites[0]
    t = hidden_states.shape[0]
    qkv, res = mb._front(s0.layer, hidden_states, residual, t)
    attn0 = s0.layer.self_attn
    md = get_forward_context().attn_metadata[attn0.kv_cache.prefix]
    meta = [md.seq_lens, md.block_tables, md.query_start_loc, md.request_distribution, positions, attn0.dcp_rank,
            attn0.rotary_emb._match_cos_sin_cache_dtype(qkv), mega_moe._padding(t, positions.device), plan.tp_rank]
    for g in plan.groups:
        op = plan.ops[group_key(plan, g)]
        flat = [x for s in g for x in site_operands(s)]
        qkv, res = op(*meta, qkv, res, flat)
        if g[-1].idx + 1 in plan.aux:
            aux_hidden_states.append(res)
    # the last call's qkv is a stand-in (its next layer is itself); the stream is the residual
    return inner.norm(res)


def operands_of(plan: Any) -> list:
    """Every module-state tensor the group ops read (anchor-coverage check)."""
    return [x for s in plan.sites for x in site_operands(s)]


def env_refusals(env: Mapping[str, str], args: str | None = None) -> list[str]:
    """ATTN_KIND=dcp4 env prerequisites (mkb_backbone.env_refusals' dcp4 branch). MODE=ws: mkb_wsd's."""
    out = []
    if (env.get("TPU_MINIMAX_M3_MK_BACKBONE_MODE", "full") or "full").strip() == "ws":
        from vllm_torchtpu.models.minimax_m3 import mkb_wsd
        return mkb_wsd.env_refusals(env, args)

    def on(name):
        return (env.get(name, "") or "0").strip().lower() not in ("0", "false", "off", "no", "")

    mode_ = env.get("TPU_MINIMAX_M3_MK_BACKBONE_MODE", "full") or "full"
    if mode_ != "full":
        out.append(f"ATTN_KIND=dcp4 runs MODE=full, got MODE={mode_}")
    if not on("TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE"):
        out.append("ATTN_KIND=dcp4 needs TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE=1 (the layer scores the indexer's small "
                   "class only: steps with a request past 64 query rows must run served)")
    if (env.get("TPU_MINIMAX_M3_MK_BACKBONE_RESTACK", "1") or "1").strip().lower() not in ("0", "false", "off", "no"):
        out.append("ATTN_KIND=dcp4 needs TPU_MINIMAX_M3_MK_BACKBONE_RESTACK=0 (it reads each layer's own expert weights)")
    if (env.get("TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS", "") or "0") != "0":
        out.append("ATTN_KIND=dcp4 has no Kernel A layers: unset TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS")
    if env.get("TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV", ""):
        out.append("ATTN_KIND=dcp4 runs the served kernels: unset TPU_MINIMAX_M3_MK_BACKBONE_TRACE_ENV")
    if not on("TPU_MINIMAX_M3_MSA_DECODE_ONE_CALL") or not on("TPU_MINIMAX_M3_MSA_DECODE_WORK_LIST_KERNEL"):
        out.append("ATTN_KIND=dcp4 needs TPU_MINIMAX_M3_MSA_DECODE_ONE_CALL=1 and _WORK_LIST_KERNEL=1 (the DCP 4 stage)")
    try:
        lo = int(env.get("TPU_MINIMAX_M3_MK_BACKBONE_MIN_TOKENS", "0") or 0)
        hi = int(env.get("TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS", "32") or 32)
        nl = int(env.get("TPU_MINIMAX_M3_MK_BACKBONE_NL", "4") or 4)
        fm = forms(env.get("TPU_MINIMAX_M3_MK_BACKBONE_DCP4_FORM", ""), nl=nl)
    except (ValueError, TypeError) as e:
        return out + [f"ATTN_KIND=dcp4: bad MIN / MAX_TOKENS / NL / DCP4_FORM ({e})"]
    if not [t for t in fm if max(lo, 1) <= t <= hi]:
        out.append(f"ATTN_KIND=dcp4: no form bucket in MIN..MAX_TOKENS {lo}..{hi} (forms {sorted(fm)})")
    if hi > 512:
        out.append("ATTN_KIND=dcp4: MAX_TOKENS <= 512 (dcp4_stage.MAX_TOKENS)")
    if args is not None:
        import re

        if not re.search(r"int4_per_token_head", args):
            out.append("ATTN_KIND=dcp4 needs the int4_per_token_head KV cache")
        if not re.search(r"decode[-_]context[-_]parallel[-_]size[= ]+4\b", args):
            out.append("ATTN_KIND=dcp4 needs --decode-context-parallel-size=4")
    return out
