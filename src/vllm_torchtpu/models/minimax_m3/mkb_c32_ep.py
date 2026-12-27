# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""TPU_MINIMAX_M3_MK_BACKBONE_C32_EP: the c32 EP MoE block as one MKB op (mkb.ep_layer.ep_moe) per EP layer.

With TPU_MINIMAX_M3_MK_BACKBONE_MODE=attn + ATTN_KIND=c32split, every attention layer runs the c32 split MKB op up to
o_proj; the served MoE then consumes the o_proj output (AR1 + residual add + post-attention norm + router + shared +
EP routed + AR2). On the decode buckets listed in TPU_MINIMAX_M3_MK_BACKBONE_C32_EP (e.g. "48,64,96"), each EP
layer instead takes the o_proj PARTIAL (no AR) and runs ONE op right after its attention op: ep_moe(xa, residual) ->
(moe_out after AR2, new residual). The served MoE module of that layer is skipped; the layer returns exactly what the
served layer returns (moe_out, residual = xa_sum + residual), so the next layer's input norm reads the same stream.

Per-bucket form (TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_FORM): "<T>=<ar>[:s<slots>][:v<MiB>][:ovl=<knobs>];..." e.g.
"48=hier_full:ovl=a+b;64=rh_i8@4:s3:ovl=a+b2+d;96=rh_bf16@4:s3:ovl=a+b2+d". <ar> is Kernel A's in-kernel AR form
(ep_layer.ep_moe ar=): flat | hier_full | hier_ag | rh_bf16 | rh_i8 | rh_i8rs (rh: "@parts"); s<slots>: the routed
weight stream's slots (a DMA depth: same bits); v<MiB>: the op's vmem limit (16..63; a tighter limit keeps XLA's
prefetches across the op in flight; same bits; absent = ep_moe default / MKB_EP_VMEM_MIB); ovl: ep_routed.overlap_knobs (a, b, b2, d, e, h; "+" or "," joined; same
bits). "T:<ar>" entries and "," between entries (62's MKB_C32B_FORM, e.g. "48:hier_ag,64:rh_i8@4") parse too.
Every listed bucket needs a form entry. The bucket selection is static (a shape guard, as SKIP_TOKENS), never an
in-graph cond.

Served semantics kept (how each is matched; c32_ep_op.md):
  - router: the layer's own gate weight (mega_moe.router_weight: the f32 GateLinear weight, or the bf16 copy both
    paths read under gate_bf16) and correction bias, Kernel A's bf16-pass router dot (the served f32 GateLinear at
    default precision), sigmoid + bias top-4 (rowmax, lowest-id ties), renorm, x routed_scaling_factor, bf16;
  - expert permutation: router rows and expert weights are loaded in slot order (moe_permutation / moe_permute
    permute_router): the stored tensors already route in physical ids; a layer whose router is NOT permuted
    (per-step _perm_table gather) is refused;
  - redundant experts: the layer's own replica-moves buffer (moe_redundant.served_table = _rx_moves, static per
    layer: registered once at load, never refreshed), TPU_MOE_REPLICA_MOVES_REFINE rounds, experts_start = rank *
    slots (checked against the layer's _experts_start at arm);
  - skip padded: the step's padding mask (token_padding, as mega_moe._padding) zeroes padded rows' router weights;
    with TPU_MOE_SKIP_PADDED_TOKENS their routes take id -1 before the moves (no load, no slot);
  - expert weights / scales: the layer's w13 / w2 and their scales as stored (bf16 pairs in i32 words under
    MOE_REQUANTIZE_SCALE_DTYPE=bfloat16, else f32);
  - shared expert: this rank's e4m3 gate_up / down slices + per-channel scales (Kernel A's bf16 dot, not the served
    split-e4m3 bits: the EP segment runs behind its own flag + GSM, DESIGN.md);
  - post-attention norm: the hoisted f32 1 + w (its NORM_STACK row when stacked).
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import torch
from jax.sharding import PartitionSpec as P

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

I32 = jnp.int32
AR_FORMS = ("flat", "hier_full", "hier_ag", "rh_bf16", "rh_i8", "rh_i8rs")
DEFAULT_SLOTS = 3
# the op's operands, in order (every one is this rank's tensor; is_padding the step's whole mask buffer)
OP_ARGS = ("xa", "res", "norm_w", "gate_w", "bias", "sh_w1", "sh_s1", "sh_w2", "sh_s2", "w13", "s13", "w2", "s2",
           "moves", "is_padding")
# qkvn (":q" forms): the next layer's operands after OP_ARGS, in the order its served input norm + qkv_proj read them
QKVN_ARGS = ("nw2", "wq", "sq")
NEXT_ATTR = "_mkb_c32ep_next"  # the next decoder layer whose input norm + qkv this layer's op runs (arm_qkvn)
# the 6144 swiglu-oai constants Kernel A / gmm_decode_stream hard-code (limit, alpha, beta)
SWIGLU = (7.0, 1.702, 1.0)


@dataclasses.dataclass(frozen=True)
class EpForm:
    ar: str = "flat"
    slots: int = DEFAULT_SLOTS
    ovl: tuple = ()  # sorted overlap knobs
    vmem: float | None = None  # the op's vmem limit in MiB (":v<MiB>"; None = ep_moe default / MKB_EP_VMEM_MIB)
    qkvn: bool = False  # ":q": the op also runs the next layer's input norm + qkv projection (Kernel A qkvn)
    scope: str | None = None  # ":sc=<knobs>": ep_routed.scope_knobs for this T (None = MKB_EP_SCOPE)
    row_chunk: int | None = None  # ":rc<N>": the routed experts on T / N token chunks (ep_layer.ep_stage row_chunk)


def parse_buckets(spec: str | None) -> tuple[int, ...]:
    """TPU_MINIMAX_M3_MK_BACKBONE_C32_EP: "48,64,96" (or "+" joined) -> (48, 64, 96); empty -> () (off)."""
    spec = (envs.TPU_MINIMAX_M3_MK_BACKBONE_C32_EP if spec is None else spec) or ""
    out = []
    for tok in re.split(r"[,+\s]+", spec.strip()):
        if not tok:
            continue
        if not tok.isdigit() or int(tok) <= 0:
            raise ValueError(f"TPU_MINIMAX_M3_MK_BACKBONE_C32_EP={spec!r}: {tok!r} is not a positive bucket size")
        out.append(int(tok))
    return tuple(sorted(set(out)))


def _check_ar(ar: str, where: str) -> None:
    base, _, parts = ar.partition("@")
    if base not in AR_FORMS:
        raise ValueError(f"{where}: AR form {ar!r} not in {AR_FORMS} (rh_*: optional @parts)")
    if parts and (not base.startswith("rh_") or not parts.isdigit() or int(parts) < 1):
        raise ValueError(f"{where}: AR form {ar!r}: '@parts' only on rh_* forms, a positive integer")


def parse_forms(spec: str | None) -> dict[int, EpForm]:
    """TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_FORM -> {T: EpForm} (module docstring)."""
    from vllm_torchtpu.kernels.experimental.mkb import ep_routed

    spec = (envs.TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_FORM if spec is None else spec) or ""
    where = f"TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_FORM={spec!r}"
    out: dict[int, EpForm] = {}
    for entry in re.split(r";|,(?=\s*\d+\s*[=:])", spec.strip()):
        entry = entry.strip()
        if not entry:
            continue
        m = re.fullmatch(r"(\d+)\s*[=:]\s*(.+)", entry)
        if m is None:
            raise ValueError(f"{where}: entry {entry!r} is not '<T>=<ar>[:s<slots>][:v<MiB>][:ovl=<knobs>]'")
        t, items = int(m.group(1)), m.group(2).split(":")
        ar = items[0].strip()
        _check_ar(ar, where)
        slots, ovl, vmem, qkvn, scope, row_chunk = DEFAULT_SLOTS, frozenset(), None, False, None, None
        for it in items[1:]:
            it = it.strip()
            if it == "q":
                qkvn = True
            elif re.fullmatch(r"rc\d+", it) and int(it[2:]) >= 16 and int(it[2:]) % 16 == 0:
                row_chunk = int(it[2:])
            elif it.startswith("sc="):
                try:
                    scope = "+".join(sorted(ep_routed.scope_knobs(it[3:])))
                except AssertionError as e:
                    raise ValueError(f"{where}: {it!r}: {e}") from None
            elif re.fullmatch(r"s\d+", it) and int(it[1:]) >= 1:
                slots = int(it[1:])
            elif re.fullmatch(r"v\d+(\.\d+)?", it) and 16 <= float(it[1:]) <= 63:
                vmem = float(it[1:])
            elif it.startswith("ovl="):
                try:
                    ovl = ep_routed.overlap_knobs(it[4:])
                except AssertionError as e:
                    raise ValueError(f"{where}: {it!r}: {e}") from None
            else:
                raise ValueError(f"{where}: unknown item {it!r} in {entry!r} (s<slots> | v<MiB 16..63> | ovl=<knobs> | q | "
                                 "sc=<scope knobs> | rc<N>)")
        if t in out:
            raise ValueError(f"{where}: T={t} given twice")
        out[t] = EpForm(ar=ar, slots=slots, ovl=tuple(sorted(ovl)), vmem=vmem, qkvn=qkvn, scope=scope,
                        row_chunk=row_chunk)
    return out


def env_refusals(env: Mapping[str, str]) -> list[str]:
    """The C32_EP items of mkb_backbone.env_refusals (MK_BACKBONE on, mode not layout)."""
    def _on(name):
        return str(env.get(name, "")).strip().lower() in ("1", "true", "yes", "on")

    raw = env.get("TPU_MINIMAX_M3_MK_BACKBONE_C32_EP", "") or ""
    form_raw = env.get("TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_FORM", "") or ""
    try:
        buckets = parse_buckets(raw)
    except ValueError as e:
        return [str(e)]
    if not buckets:
        return [] if not form_raw.strip() else [
            "TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_FORM is set but TPU_MINIMAX_M3_MK_BACKBONE_C32_EP is empty (off)"]
    out = []
    mode_ = env.get("TPU_MINIMAX_M3_MK_BACKBONE_MODE", "full") or "full"
    kind = env.get("TPU_MINIMAX_M3_MK_BACKBONE_ATTN_KIND", "c16") or "c16"
    if mode_ != "attn" or kind != "c32split":
        out.append(f"TPU_MINIMAX_M3_MK_BACKBONE_C32_EP needs TPU_MINIMAX_M3_MK_BACKBONE_MODE=attn and ATTN_KIND=c32split "
                   f"(got mode {mode_!r}, kind {kind!r})")
    try:
        forms = parse_forms(form_raw)
    except ValueError as e:
        return out + [str(e)]
    if missing := [t for t in buckets if t not in forms]:
        out.append(f"TPU_MINIMAX_M3_MK_BACKBONE_C32_EP buckets {missing} have no TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_FORM "
                   "entry ('<T>=<ar>[:s<slots>][:v<MiB>][:ovl=<knobs>]')")
    if extra := sorted(set(forms) - set(buckets)):
        out.append(f"TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_FORM has entries {extra} outside TPU_MINIMAX_M3_MK_BACKBONE_C32_EP")
    try:
        lo = int(env.get("TPU_MINIMAX_M3_MK_BACKBONE_MIN_TOKENS", "0") or 0)
        hi = int(env.get("TPU_MINIMAX_M3_MK_BACKBONE_MAX_TOKENS", "32") or 32)
    except ValueError:
        lo, hi = 0, 32
    skip = {int(s) for s in re.split(r"[,\s]+", env.get("TPU_MINIMAX_M3_MK_BACKBONE_SKIP_TOKENS", "") or "")
            if s.isdigit()}
    for t in buckets:
        if not max(lo, 1) <= t <= hi or t in skip:
            out.append(f"TPU_MINIMAX_M3_MK_BACKBONE_C32_EP bucket {t} is not an MKB bucket (MIN..MAX_TOKENS = {lo}..{hi}, "
                       f"SKIP_TOKENS {sorted(skip) or '-'})")
        if t % 16:
            out.append(f"TPU_MINIMAX_M3_MK_BACKBONE_C32_EP bucket {t}: not a multiple of 16 (the decode buckets / the "
                       "routed stream's row tiling)")
        rc = forms[t].row_chunk if t in forms and forms[t].row_chunk else t
        if rc * 4 > 512 or t % rc:
            out.append(f"TPU_MINIMAX_M3_MK_BACKBONE_C32_EP bucket {t}: T x top-4 > 512 routes per row chunk (route_prep "
                       "/ one-hot path); give the form a row chunk ':rc<N>' (N x 4 <= 512, N divides T; needs no "
                       "redundant experts)")
    for t, f in forms.items():
        if f.ar.startswith("hier_") and int(env.get("TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS", "0") or 0) <= 0:
            out.append(f"C32_EP_FORM T={t} {f.ar} needs TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS > 0 (the two-level layout "
                       "table)")
        if f.ar.startswith("rh_") and int(env.get("TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS", "0") or 0) <= 0:
            out.append(f"C32_EP_FORM T={t} {f.ar} needs TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS > 0 (the RH layout table)")
    if not (_on("TPU_MOE_NVFP4_SKIP_PADDED") and _on("TPU_MOE_SKIP_PADDED_TOKENS")):
        out.append("TPU_MINIMAX_M3_MK_BACKBONE_C32_EP mirrors the c32 served skip-padded routing: needs "
                   "TPU_MOE_NVFP4_SKIP_PADDED=1 and TPU_MOE_SKIP_PADDED_TOKENS=1")
    try:
        red = int(env.get("VLLM_TPU_MOE_REDUNDANT_EXPERTS", "0") or 0)
    except ValueError:
        red = 0
    if red > 0 and not _on("TPU_MOE_REPLICA_ASSIGN_MOVES"):
        out.append("TPU_MINIMAX_M3_MK_BACKBONE_C32_EP with VLLM_TPU_MOE_REDUNDANT_EXPERTS needs "
                   "TPU_MOE_REPLICA_ASSIGN_MOVES=1 (the moves table ep_routed walks)")
    if not _on("TPU_MOE_ROUTE_PREP") or not (env.get("TPU_GMM_V2_DECODE_STREAM", "") or "").strip():
        out.append("TPU_MINIMAX_M3_MK_BACKBONE_C32_EP mirrors the served route_prep + gmm_decode_stream EP path: needs "
                   "TPU_MOE_ROUTE_PREP=1 and TPU_GMM_V2_DECODE_STREAM")
    if _on("TPU_MOE_TOPK_WEIGHTS_FLOAT32") or (env.get("TPU_MOE_ROUTER_TOPK", "rowmax") or "rowmax") != "rowmax":
        out.append("TPU_MINIMAX_M3_MK_BACKBONE_C32_EP needs bf16 rowmax top-k routing weights (TPU_MOE_ROUTER_TOPK=rowmax, "
                   "TPU_MOE_TOPK_WEIGHTS_FLOAT32 off)")
    if (env.get("TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS", "0") or "0").strip() not in ("", "0"):
        out.append("TPU_MINIMAX_M3_MK_BACKBONE_C32_EP needs TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS=0 (c32: every MoE layer EP)")
    return out


# --------------------------------------------------------------------------------------------- the op
@dataclasses.dataclass(frozen=True)
class EpCfg:
    """The statics of the C32_EP op (shared by every EP layer; the rest comes from the operands' shapes)."""

    axis: str
    n: int
    num_experts: int
    local: int
    groups: int
    topk: int
    routed_scale: float
    eps: float
    refine: int
    skip_padded: bool
    chunk: int
    forms: tuple  # ((T, EpForm), ...)
    interpret: bool = False


def op_body(cfg: EpCfg, tabs: Mapping[str, Any] | None = None, qkvn: tuple | None = None):
    """The per-rank body: OP_ARGS -> (moe_out [T, H] bf16 after AR2, new residual [T, H] bf16). The bucket's form is
    a static lookup on T (the op is traced per bucket). tabs: {"hier": tp_all_reduce_hier table, "rh":
    tp_all_reduce_rh table} (numpy; constants of the trace). qkvn = (next norm weight needs + 1, next norm eps): the
    body also takes the next layer's (input-norm weight, qkv weight [H, Nq] e4m3, qkv scale [Nq]) and returns (next
    qkv [T, Nq], new residual) (Kernel A qkvn, chunk form) on the buckets whose form has ":q"."""
    from vllm_torchtpu.kernels.experimental.mkb import ep_layer

    forms = dict(cfg.forms)
    tabs = dict(tabs or {})

    def body(xa, res, norm_w, gate_w, bias, sh_w1, sh_s1, sh_w2, sh_s2, w13, s13, w2, s2, moves, is_padding, *nxt):
        t = int(xa.shape[0])
        if t not in forms:
            raise ValueError(f"mkb c32 EP op traced at T={t}, outside TPU_MINIMAX_M3_MK_BACKBONE_C32_EP {sorted(forms)}")
        f = forms[t]
        tab = None
        if f.ar != "flat":
            tab = tabs.get("hier" if f.ar.startswith("hier_") else "rh")
            if tab is None:
                raise ValueError(f"mkb c32 EP op T={t}: AR form {f.ar} has no layout table (not armed)")
        # padded rows: token_padding marks the suffix [valid, T) (TokenPaddingState.update); the step's whole mask
        # buffer comes in unsliced (mega_moe._padding), its first T rows are this step's
        valid = jnp.sum(jnp.logical_not(is_padding.reshape(-1)[:t]).astype(I32))
        # the MK stacks arrive typed (float4_e2m1fn; 81ef813b67 dropped stacked.as_fp4)
        qkv_next, eps2 = None, 1e-6
        if qkvn is not None:
            if not f.qkvn:
                raise ValueError(f"mkb c32 EP qkvn op traced at T={t}, whose C32_EP_FORM has no ':q'")
            nw2, wq, sq = nxt
            qkv_next, eps2 = (nw2.astype(jnp.float32) + (1.0 if qkvn[0] else 0.0), wq, sq), float(qkvn[1])
        return ep_layer.ep_moe(
            xa, res, norm_w, gate_w, bias, sh_w1, sh_s1, sh_w2, sh_s2, w13[None], s13[None], w2[None], s2[None],
            moves.reshape(-1), jnp.zeros((), I32), n=cfg.n, rank_axis=cfg.axis, num_experts=cfg.num_experts,
            local=cfg.local, groups=cfg.groups, topk=cfg.topk, routed_scale=cfg.routed_scale, eps=cfg.eps,
            chunk=cfg.chunk, slots=f.slots, refine=cfg.refine, skip_padded=cfg.skip_padded, valid=valid,
            ar=f.ar, ar_tab=tab, interpret=cfg.interpret, overlap=",".join(f.ovl),
            vmem_mib=f.vmem, qkv_next=qkv_next, qkvn_eps=eps2, scope=f.scope, row_chunk=f.row_chunk)

    return body


def build_op(mesh, cfg: EpCfg, tabs: Mapping[str, Any], name: str, qkvn: tuple | None = None):
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    names = OP_ARGS + (QKVN_ARGS if qkvn is not None else ())

    def fake(xa, res, *rest):
        if qkvn is not None:  # (next qkv [T, Nq], residual), as mega_moe._build_qkvn_op
            return xa.new_empty((xa.shape[0], rest[-2].shape[1])), torch.empty_like(res)
        return torch.empty_like(xa), torch.empty_like(res)

    return mb._jax_op(name, mesh, op_body(cfg, tabs, qkvn), names, tuple(P(cfg.axis) for _ in names),
                      (P(cfg.axis), P(cfg.axis)), fake, over={})


# ------------------------------------------------------------------------------------------- arming
def layer_refusal(layer: Any, n: int) -> str | None:
    """Why this decoder layer's MoE cannot run as the C32_EP op (None: it can). Checked the same on every rank."""
    from vllm_torchtpu.layers.adapter import moe_redundant, moe_routing, moe_tp_dense
    from vllm_torchtpu.models.minimax_m3 import mega_moe, norm_hoist

    if not getattr(layer, "is_moe_layer", False):
        return "dense layer"
    if mega_moe.OP_ATTR in layer.__dict__:
        return "Kernel A layer (TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS)"
    moe = layer.block_sparse_moe
    runner = moe.experts
    routed = runner.routed_experts
    if moe_tp_dense.active(routed):
        return "TP-dense copy (TPU_MOE_TP_DENSE_FP4_MAX_TOKENS)"
    if envs.TPU_MOE_TOPK_WEIGHTS_FLOAT32 or moe_routing._ROUTER_TOPK != "rowmax":
        return "routing weights in f32 or sort top-k"
    if moe_routing._SIMULATION_STRATEGY is not None or routed.custom_routing_function is not None:
        return "custom or simulated routing"
    if routed.scoring_func != "sigmoid" or not routed.renormalize or routed.use_grouped_topk:
        return "router is not sigmoid + renormalize"
    if runner.routed_scaling_factor != 1.0:
        return "runner-side routed scale"
    if moe.e_score_correction_bias is None:
        return "no correction bias"
    if getattr(routed, "_perm_table", None) is not None and not getattr(routed, "_perm_router", False):
        return "expert permutation by a per-step gather (router rows not permuted at load)"
    sw = []
    for a, d in (("swiglu_limit", SWIGLU[0]), ("swiglu_alpha", SWIGLU[1]), ("swiglu_beta", SWIGLU[2])):
        v = next((getattr(m, a) for m in (routed, runner) if getattr(m, a, None) is not None), d)
        sw.append(float(v))
    sw = tuple(sw)
    if sw != SWIGLU:
        return f"swiglu {sw} != {SWIGLU} (Kernel A / the stream hard-code it)"
    gu, dn = moe.shared_experts.gate_up_proj, moe.shared_experts.down_proj
    for lin in (gu, dn):
        w, s = lin.weight, getattr(lin, "weight_scale", None)
        if w.dtype != torch.float8_e4m3fn or s is None or s.dim() != 1 or getattr(lin, "bias", None) is not None:
            return "shared expert linears are not e4m3 per-channel"
    if envs.TPU_MINIMAX_M3_FP8_W8A8_MAX_ROWS:
        return "shared expert W8A8 at small rows"
    g = mega_moe.router_weight(moe)
    if g.dtype not in (torch.float32, torch.bfloat16) or g.dim() != 2:
        return f"router weight {g.dtype} {tuple(g.shape)}"
    if norm_hoist.hoisted_weight(layer.post_attention_layernorm) is None:
        return "post-attention norm not hoisted (TPU_MINIMAX_M3_NORM_WEIGHT_HOIST)"
    if moe_redundant.native_experts(routed) is None or moe_redundant.served_table(routed) is None \
            or not moe_redundant.MOVES:
        # ep_routed walks a replica-moves table (the c32 served rx2 + MOVES)
        return "no replica moves table (VLLM_TPU_MOE_REDUNDANT_EXPERTS + TPU_MOE_REPLICA_ASSIGN_MOVES)"
    e = int(g.shape[0])
    if e % n:
        return f"{e} experts over {n} ranks"
    s13 = routed.w13_weight_scale
    if s13.dim() != 4 or s13.dtype not in (torch.int32, torch.float32):
        return f"w13 scale {s13.dtype} {tuple(s13.shape)} (not [G, K/128, 1, N] f32 / bf16 pairs)"
    return None


def layer_geom(layer: Any, n: int) -> tuple[int, int, int]:
    """(num_experts, native experts per rank, slots per rank) of an EP layer."""
    from vllm_torchtpu.layers.adapter import mkb_layout, moe_redundant

    routed = layer.block_sparse_moe.experts.routed_experts
    e = int(layer.block_sparse_moe.gate.weight.shape[0])
    local = moe_redundant.native_experts(routed) or e // n
    # restack_ep drops routed.w13_weight (the [L, ...] stacks hold it): read the slot count through ep_operands
    return e, int(local), int(mkb_layout.ep_operands(routed)[0].shape[-3])


def cfg_for(layer: Any, axis: str, n: int, forms: Mapping[int, EpForm]) -> EpCfg:
    from vllm_torchtpu.kernels.megablox import gmm_decode_stream as gds
    from vllm_torchtpu.layers.adapter import moe_redundant

    routed = layer.block_sparse_moe.experts.routed_experts
    e, local, groups = layer_geom(layer, n)
    spec = gds.parse_spec(envs.TPU_GMM_V2_DECODE_STREAM)
    chunk = int(spec[0]) if spec else 1536
    return EpCfg(axis=axis, n=n, num_experts=e, local=local, groups=groups,
                 topk=int(routed.top_k if hasattr(routed, "top_k") else 4),
                 routed_scale=float(routed.routed_scaling_factor),
                 eps=float(layer.post_attention_layernorm.variance_epsilon),
                 refine=int(moe_redundant.MOVES_REFINE),
                 skip_padded=bool(envs.TPU_MOE_NVFP4_SKIP_PADDED and envs.TPU_MOE_SKIP_PADDED_TOKENS),
                 chunk=chunk, forms=tuple(sorted(forms.items())))


SCALE_F32 = "_mkb_scale_f32"  # f32 copy of a shared linear's bf16 weight_scale (persist_f32_scales)


def persist_f32_scales(layer: Any) -> None:
    """Register an f32 copy of the shared experts' bf16 weight scales (gate_up / down) on their linears. Kernel A
    takes f32 scales: passed bf16, ep_moe widens them in the graph, 2 TensorCore converts (+ their VMEM staging) per
    layer per step; the copy is exact (bf16 -> f32), so the op keeps its bits. A buffer on the layer: the anchor list
    (mkb_backbone._anchor_operands: every site layer's buffers) reads it in the served trace too."""
    sh = layer.block_sparse_moe.shared_experts
    for lin in (sh.gate_up_proj, sh.down_proj):
        s = lin.weight_scale
        if s.dtype != torch.float32 and lin._buffers.get(SCALE_F32) is None:
            lin.register_buffer(SCALE_F32, s.detach().to(torch.float32), persistent=False)


def persist_bf16_router(layer: Any) -> None:
    """Register mega_moe's bf16 router copy (gate_bf16) when Kernel A did not (no TPU_MINIMAX_M3_MEGA_MOE_OPTS
    gate_bf16, e.g. c32). The router reads bf16(gate) either way (same bits); with the f32 weight the op holds a
    3 MiB gate plus its bf16 cast in VMEM and MKB_EP_SCOPE k (gate_borrow) is a no-op, unlike the AOT / mb cases."""
    from vllm_torchtpu.models.minimax_m3 import mega_moe
    from vllm_torchtpu.models.minimax_m3.moe import ROUTER_BF16

    moe = layer.block_sparse_moe
    if moe.gate._buffers.get(ROUTER_BF16) is None:
        mega_moe.persist_bf16_router(moe)


def shared_scale(lin: Any) -> torch.Tensor:
    """The scale operand the op takes for a shared linear: the f32 copy when armed, else weight_scale."""
    s = lin._buffers.get(SCALE_F32)
    return lin.weight_scale if s is None else s


def arm(plan: Any, layers: list, armed: Any, n: int) -> int:
    """mkb_backbone._arm_attn_c32's C32_EP step: one op for every EP layer (keyed on EpCfg), plan.ep_by_attn =
    {attention layer_id: op key}, plan.ep_buckets. Raises when a listed bucket or any MoE layer cannot be served
    (every MoE layer takes the op on a C32_EP bucket; the dense layers keep their served MLP)."""
    from vllm.distributed import get_tp_group

    from vllm_torchtpu.distributed import pallas_all_reduce

    buckets = parse_buckets(None)
    if not buckets:
        return 0
    name = "TPU_MINIMAX_M3_MK_BACKBONE_C32_EP"
    forms = parse_forms(None)
    if missing := [t for t in buckets if t not in forms]:
        raise RuntimeError(f"{name}: buckets {missing} have no TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_FORM entry")
    forms = {t: forms[t] for t in buckets}
    tabs = {}
    if any(f.ar.startswith("hier_") for f in forms.values()):
        tabs["hier"] = pallas_all_reduce._hier_table(armed.mesh, n, 0)
    if any(f.ar.startswith("rh_") for f in forms.values()):
        tabs["rh"] = pallas_all_reduce._rh_table(armed.mesh, n)
    if none := [k for k, v in tabs.items() if v is None]:
        raise RuntimeError(f"{name}: no {none} all-reduce layout table on this mesh (forms {forms})")
    tp_rank = int(get_tp_group().rank_in_group)
    site_idx = {s.idx for s in plan.sites}
    reasons, eps = {}, []
    for i, ly in enumerate(layers):
        if not getattr(ly, "is_moe_layer", False):
            continue
        if i not in site_idx:
            reasons["attention not on the c32 MKB op"] = reasons.get("attention not on the c32 MKB op", 0) + 1
            continue
        why = layer_refusal(ly, n)
        if why is not None:
            reasons[why] = reasons.get(why, 0) + 1
            continue
        eps.append(i)
    if reasons or not eps:
        raise RuntimeError(f"{name}: MoE layers not armable: {reasons or 'none found'}")
    for i in eps:
        ly = layers[i]
        c = cfg_for(ly, plan.axis, n, forms)
        h = int(ly.post_attention_layernorm.weight.shape[0])
        for t, f in forms.items():
            _check_form(t, f, h, n, c)
        start = getattr(ly.block_sparse_moe.experts.routed_experts, "_experts_start", None)
        if start is not None and int(start) != tp_rank * c.groups:
            raise RuntimeError(f"{name}: layer {i} experts_start {int(start)} != rank {tp_rank} x {c.groups} slots (the "
                               "op takes rank x slots from its mesh index)")
        persist_f32_scales(ly)
        persist_bf16_router(ly)
        key = ("c32ep", c)
        if key not in plan.ops:
            plan.ops[key] = build_op(plan.mesh, c, tabs, f"pallas::minimax_m3_mkb_c32ep_{len(plan.ops)}")
        plan.ep_by_attn[ly.self_attn.layer_id] = key
    plan.ep_buckets = buckets
    plan.ep_windows = windows(buckets, _paddings())
    nq = arm_qkvn(plan, layers, eps, forms, tabs)
    n1 = arm_onecall(plan, layers, eps, forms, tabs)
    logger.warning("[mkb] %s: the MoE block of layers %d..%d (%d EP layers) as the c32 EP op at T %s (forms %s, "
                   "guard windows %s); other buckets keep the served MoE; qkvn on %d layers at T %s", name, eps[0],
                   eps[-1], len(eps), list(buckets),
                   {t: (f.ar, f.slots, "+".join(f.ovl) or "-") for t, f in forms.items()}, plan.ep_windows, nq,
                   list(plan.ep_q_buckets))
    if n1:
        logger.warning("[mkb] %s_ONECALL: attention + o_proj + EP MoE block as one call on %d EP layers at T %s",
                       name, n1, list(plan.ep1_buckets))
    return len(eps)


# ----------------------------------------------------------------------------------- one call (C32_EP_ONECALL)
# On the listed C32_EP buckets every EP layer runs mkb.c32_ep_layer.c32_split_ep_layer: the c32split attention +
# in-kernel o_proj and the EP MoE block (Kernel A body with the EP routed hook) in ONE parent call, in place of the
# c32split op followed by the EP op. Same stages and bits as the two-call pair (mb j-8649948b seq:one BITWISE T32/48/64);
# the gain is one served per-call entry gap per layer (EP op head 10-17 us at T48-96, epsc v2 j-c5010593).


def parse_onecall(spec: str | None = None) -> tuple[int, ...]:
    """TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_ONECALL: "48,64" -> (48, 64); empty -> () (off)."""
    spec = getattr(envs, "TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_ONECALL", "") if spec is None else spec
    return parse_buckets(spec or "")


def onecall_body(c32c: Any, cfg: EpCfg, tabs: Mapping[str, Any] | None = None):
    """C32_LAYER_ARGS + OP_ARGS[1:] -> (moe_out [T, H] bf16 after AR2, new residual [T, H] bf16)."""
    from vllm_torchtpu.kernels.experimental.mkb import c32_ep_layer
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    forms = dict(cfg.forms)
    tabs = dict(tabs or {})

    def tail_fn(plan, meta3, qkv, cos_sin, qk_tab, kv, idx, sc, o_w, o_s2, s_table, me, geom, extra):
        res, norm_w, gate_w, bias, sh_w1, sh_s1, sh_w2, sh_s2, w13, s13, w2, s2, moves, is_padding = extra
        t = int(qkv.shape[0])
        if t not in forms or forms[t].qkvn:
            raise ValueError(f"mkb c32 EP one-call op traced at T={t}: needs a C32_EP_FORM entry without ':q'")
        f = forms[t]
        tab = None
        if f.ar != "flat":
            tab = tabs.get("hier" if f.ar.startswith("hier_") else "rh")
            if tab is None:
                raise ValueError(f"mkb c32 EP one-call op T={t}: AR form {f.ar} has no layout table (not armed)")
        valid = jnp.sum(jnp.logical_not(is_padding.reshape(-1)[:t]).astype(jnp.int32))
        # the MK stacks arrive typed (float4_e2m1fn; 81ef813b67 dropped stacked.as_fp4)
        mo, ro, *_ = c32_ep_layer.c32_split_ep_layer(
            plan, meta3, qkv, cos_sin, qk_tab, kv, idx, sc, o_w, o_s2, s_table, me, res, norm_w, bias, sh_s1, sh_s2,
            gate_w, sh_w1, sh_w2, w13, s13, w2, s2, moves.reshape(-1), row0=c32c.row0, geom=geom,
            num_experts=cfg.num_experts, local=cfg.local, groups=cfg.groups, refine=cfg.refine,
            skip_padded=cfg.skip_padded, valid=valid, chunk=cfg.chunk, slots=f.slots, interpret=cfg.interpret,
            alias_caches=cfg.interpret, ar=f.ar, ar_tab=tab, overlap=",".join(f.ovl), rank_axis=cfg.axis,
            topk=cfg.topk, routed_scale=cfg.routed_scale, eps=cfg.eps,
            # T64: the scoped gathered-rows buffer goes 6.5 KB over the 63 MiB cap (AOT); the o_proj weight's
            # buffer (dead after o_proj) holds it instead, as at T96
            reuse_ow=t >= 64)
        return mo, ro

    return mb.c32_layer_core(c32c, tail_fn=tail_fn)


def build_onecall_op(mesh, c32c: Any, cfg: EpCfg, tabs: Mapping[str, Any], name: str):
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    names = mb.C32_LAYER_ARGS + OP_ARGS[1:]
    ir = names.index("res")

    def fake(*a):
        return torch.empty_like(a[ir]), torch.empty_like(a[ir])

    return mb._jax_op(name, mesh, onecall_body(c32c, cfg, tabs), names, tuple(P(cfg.axis) for _ in names),
                      (P(cfg.axis), P(cfg.axis)), fake, over={})


def onecall_refusals(plan: Any, forms: Mapping[int, EpForm], buckets: tuple) -> list[str]:
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    out = []
    if plan.attn_kind != "c32split":
        out.append(f"ATTN_KIND {plan.attn_kind} (one call needs c32split)")
    if not mb.route_large():
        out.append("TPU_MINIMAX_M3_MK_BACKBONE_ROUTE_LARGE off (one call has no in-op large-class fallback)")
    split_max = int(getattr(envs, "TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS", 0) or 0)
    for t in buckets:
        if t not in forms:
            out.append(f"T{t} not a C32_EP bucket")
        elif forms[t].qkvn:
            out.append(f"T{t} form has ':q' (one call has no qkvn)")
        if t > split_max:
            out.append(f"T{t} > TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS={split_max} (o_proj not in-kernel)")
    return out


def arm_onecall(plan: Any, layers: list, eps: list, forms: Mapping[int, EpForm], tabs: Mapping[str, Any]) -> int:
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    buckets = parse_onecall()
    if not buckets:
        return 0
    if why := onecall_refusals(plan, forms, buckets):
        raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE_C32_EP_ONECALL={list(buckets)}: {why}")
    for i in eps:
        ly = layers[i]
        lid = ly.self_attn.layer_id
        c32c = mb._c32_cfg(plan, plan.by_layer[lid])
        c = cfg_for(ly, plan.axis, plan.n, forms)
        key = ("c32ep1", c32c, c)
        if key not in plan.ops:
            plan.ops[key] = build_onecall_op(plan.mesh, c32c, c, tabs, f"pallas::minimax_m3_mkb_c32ep1_{len(plan.ops)}")
        plan.ep1_by_attn[lid] = key
    plan.ep1_buckets = buckets
    plan.ep1_windows = windows(buckets, _paddings())
    return len(eps)


def on_step_1(plan: Any, num_tokens) -> bool:
    """begin_step's static test for the C32_EP_ONECALL buckets."""
    if not getattr(plan, "ep1_buckets", ()):
        return False
    return any(lo < num_tokens < hi for lo, hi in (plan.ep1_windows or windows(plan.ep1_buckets)))


def onecall_applies(layer: Any, step: dict | None) -> bool:
    return (applies(layer, step) and bool(step.get("c32ep1"))
            and getattr(layer.self_attn, "layer_id", None) in step["plan"].ep1_by_attn)


def forward_onecall(layer: Any, step: dict, qkv: torch.Tensor, residual: torch.Tensor):
    """The whole layer after qkv_proj in one call: (moe_out, new residual), the served layer's return."""
    from vllm.forward_context import get_forward_context

    from vllm_torchtpu.layers.adapter import moe_redundant
    from vllm_torchtpu.models.minimax_m3 import mega_moe, norm_hoist
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    plan, p = step["plan"], step["p"]
    attn = layer.self_attn
    md = get_forward_context().attn_metadata[attn.kv_cache.prefix]
    moe = layer.block_sparse_moe
    routed = moe.experts.routed_experts
    gu, dn = moe.shared_experts.gate_up_proj, moe.shared_experts.down_proj
    op = plan.ops[plan.ep1_by_attn[attn.layer_id]]
    return op(*[p[nm] for nm in mb.C32_PLAN_OUT], qkv, md.seq_lens, md.block_tables, md.query_start_loc,
              md.request_distribution, norm_hoist._stacked(attn, norm_hoist.QK_TABLE), attn.kv_cache.kv_cache,
              attn.index_cache.kv_cache, attn.scale_cache.kv_cache, attn.o_proj.weight,
              mb._f32(attn.o_proj, "weight_scale"),
              residual, norm_hoist.hoisted_weight(layer.post_attention_layernorm), mega_moe.router_weight(moe),
              moe.e_score_correction_bias, gu.weight, shared_scale(gu), dn.weight, shared_scale(dn),
              routed.w13_weight, routed.w13_weight_scale, routed.w2_weight, routed.w2_weight_scale,
              moe_redundant.served_table(routed), mega_moe._padding(qkv.shape[0], qkv.device))


def qkvn_refusal(layer: Any, nxt: Any, nxt_is_ep: bool) -> str | None:
    """Why this EP layer's op cannot also run nxt's input norm + qkv projection (None: it can)."""
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    if nxt is None or not nxt_is_ep:
        return "next layer is not a C32_EP layer (last MoE layer)"
    if not isinstance(nxt.input_layernorm, GemmaRMSNorm):
        return "next input norm is not a Gemma RMSNorm"
    lin = nxt.self_attn.qkv_proj
    w, s = lin.weight, getattr(lin, "weight_scale", None)
    if w.dtype != torch.float8_e4m3fn or w.dim() != 2 or s is None or s.dim() != 1 or int(s.shape[0]) != int(
            w.shape[1]) or getattr(lin, "bias", None) is not None:
        return "next qkv_proj is not an e4m3 [H, N] per-channel linear"
    if int(w.shape[0]) != int(layer.post_attention_layernorm.weight.shape[0]):
        return "next qkv_proj contracts another width"
    return None


def arm_qkvn(plan: Any, layers: list, eps: list, forms: Mapping[int, EpForm], tabs: Mapping[str, Any]) -> int:
    """":q" forms: every EP layer whose next decoder layer is also an EP layer takes that layer's input norm + qkv
    projection into its op (NEXT_ATTR, plan.ep_q_by_attn); returns the count. The next layer then starts from the
    qkv (model.py qkv_in), its served front skipped."""
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    qb = tuple(sorted(t for t, f in forms.items() if f.qkvn))
    plan.ep_q_buckets = qb
    plan.ep_q_windows = windows(qb, _paddings()) if qb else ()
    if not qb:
        return 0
    idx = set(eps)
    count, reasons = 0, {}
    for i in eps:
        ly = layers[i]
        nxt = layers[i + 1] if i + 1 < len(layers) else None
        why = qkvn_refusal(ly, nxt, i + 1 in idx)
        if why is not None:
            reasons[why] = reasons.get(why, 0) + 1
            continue
        norm = nxt.input_layernorm
        q = (norm_hoist.hoisted_weight(norm) is None, float(norm.variance_epsilon))
        c = plan.ep_by_attn[ly.self_attn.layer_id][1]  # the layer's EpCfg (key ("c32ep", cfg))
        key = ("c32ep_q", c, q)
        if key not in plan.ops:
            plan.ops[key] = build_op(plan.mesh, c, tabs, f"pallas::minimax_m3_mkb_c32ep_q_{len(plan.ops)}", q)
        plan.ep_q_by_attn[ly.self_attn.layer_id] = key
        ly.__dict__[NEXT_ATTR] = nxt
        count += 1
    if reasons:
        logger.warning("[mkb] C32_EP qkvn not on: %s", reasons)
    return count


def _check_form(t: int, f: EpForm, h: int, n: int, c: EpCfg) -> None:
    """Static checks of one bucket's form (raise at arm, not at the first trace)."""
    from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk

    if mk.padded_rows(t) != t:
        raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE_C32_EP: T={t} is not a multiple of {mk.ROW_ALIGN}")
    if t * c.topk > 512:
        raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE_C32_EP: T={t} x top-{c.topk} > 512 routes")
    if mk.rh_form(f.ar) is not None:
        try:
            mk.rh_normalize(f.ar, t, h, n)
        except ValueError as e:
            raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE_C32_EP: T={t} {f.ar}: {e}") from None


# ------------------------------------------------------------------------------------------ the call site
def windows(buckets, paddings=None) -> tuple:
    """Each C32_EP bucket b as an open interval (lo, hi) holding no other compile bucket (lo / hi: the buckets next
    to b; none known: b -/+ 8, the decode tile). on_step tests lo < T < hi, never b <= T <= b: on the trace at hint
    T = b two closed bounds pin the marked-dynamic token dim to b, a specialization Dynamo refuses ("Constraints
    violated (L['input_ids'].size()[0])", the SKIP_TOKENS boot failure, c32a/ab_dyn_boot.md). The open interval's
    range [lo + 1, hi - 1] does not collapse and holds b alone, so shape_variants hands that trace exactly b."""
    pads = sorted(set(paddings or ()))
    out = []
    for b in sorted(buckets):
        lo = max((p for p in pads if p < b), default=b - 8)
        hi = min((p for p in pads if p > b), default=b + 8)
        out.append((lo, hi))
    return tuple(out)


def _paddings() -> tuple:
    """The runner's compile buckets: mkb_backbone._PADDINGS (recorded by arm_route_large, when that exists), else the
    current vLLM config's compile_sizes (the TPU runner pads every step to one of them); () when neither is known."""
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    rec = getattr(mb, "_PADDINGS", None)
    if isinstance(rec, dict) and rec.get("p"):
        return tuple(int(p) for p in rec["p"])
    try:
        from vllm.config import get_current_vllm_config

        sizes = get_current_vllm_config().compilation_config.compile_sizes or ()
        return tuple(int(p) for p in sizes if isinstance(p, int))
    except Exception:  # no current config (tests)
        return ()


def on_step(plan: Any, num_tokens) -> bool:
    """begin_step's static bucket test (a shape guard): whether this step's T is a C32_EP bucket. Off (no buckets):
    False with no guard."""
    if not plan.ep_buckets:
        return False
    return any(lo < num_tokens < hi for lo, hi in (plan.ep_windows or windows(plan.ep_buckets)))


def on_step_q(plan: Any, num_tokens) -> bool:
    """begin_step's static test for the ':q' buckets (qkvn layers fold the next layer's front)."""
    if not plan.ep_q_buckets:
        return False
    return any(lo < num_tokens < hi for lo, hi in (plan.ep_q_windows or windows(plan.ep_q_buckets)))


def folds_next_qkv(layer: Any, step: dict | None) -> bool:
    """Whether this layer's op returns (next layer's qkv, residual stream) on this step (a shape guard)."""
    return bool(step) and bool(step.get("c32ep_q")) and NEXT_ATTR in layer.__dict__ and applies(layer, step)


def applies(layer: Any, step: dict | None) -> bool:
    """Whether this decoder layer's MoE runs as the C32_EP op on this step (step["c32ep"]: the static bucket test of
    begin_step)."""
    if not step or not step.get("c32ep"):
        return False
    return getattr(layer.self_attn, "layer_id", None) in step["plan"].ep_by_attn


def forward(layer: Any, step: dict, xa: torch.Tensor, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The layer's MoE block on the o_proj partial xa: (moe_out, new residual), the served layer's return."""
    from vllm_torchtpu.layers.adapter import moe_redundant
    from vllm_torchtpu.models.minimax_m3 import mega_moe, norm_hoist

    plan = step["plan"]
    moe = layer.block_sparse_moe
    routed = moe.experts.routed_experts
    shared = moe.shared_experts
    gu, dn = shared.gate_up_proj, shared.down_proj
    nxt_ops = ()
    if folds_next_qkv(layer, step):
        # the next layer's tensors in the order its served input norm + qkv_proj first read them
        nxt = layer.__dict__[NEXT_ATTR]
        nn2, lin = nxt.input_layernorm, nxt.self_attn.qkv_proj
        nw2 = norm_hoist.hoisted_weight(nn2)
        nxt_ops = (nn2.weight if nw2 is None else nw2, lin.weight, lin.weight_scale)
        op = plan.ops[plan.ep_q_by_attn[layer.self_attn.layer_id]]
    else:
        op = plan.ops[plan.ep_by_attn[layer.self_attn.layer_id]]
    return op(xa, residual, norm_hoist.hoisted_weight(layer.post_attention_layernorm), mega_moe.router_weight(moe),
              moe.e_score_correction_bias, gu.weight, shared_scale(gu), dn.weight, shared_scale(dn),
              routed.w13_weight, routed.w13_weight_scale, routed.w2_weight, routed.w2_weight_scale,
              moe_redundant.served_table(routed), mega_moe._padding(xa.shape[0], xa.device), *nxt_ops)


def operands_of(layer: Any) -> list[torch.Tensor]:
    """The module-state tensors forward reads (for the anchor-coverage check)."""
    from vllm_torchtpu.layers.adapter import moe_redundant
    from vllm_torchtpu.models.minimax_m3 import mega_moe, norm_hoist

    moe = layer.block_sparse_moe
    routed = moe.experts.routed_experts
    sh = moe.shared_experts
    out = [norm_hoist.hoisted_weight(layer.post_attention_layernorm), mega_moe.router_weight(moe),
           moe.e_score_correction_bias, sh.gate_up_proj.weight, shared_scale(sh.gate_up_proj), sh.down_proj.weight,
           shared_scale(sh.down_proj), routed.w13_weight, routed.w13_weight_scale, routed.w2_weight,
           routed.w2_weight_scale]
    mv = moe_redundant.served_table(routed)
    return out + ([mv] if mv is not None else [])


def unanchored(inner: Any, plan: Any, anchored: list) -> list[str]:
    """The C32_EP op's module-state operands missing from the anchor list (mkb_backbone._anchor_operands): each must be
    first read there in every trace, else the MKB bucket trace and a served one differ in input order and the bucket
    hand-over is refused at boot. A NORM_STACK row is a view of its stack: the stack must be anchored."""
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    ids = {id(t) for t in anchored}
    by_attn = {s.layer.self_attn.layer_id: s.layer for s in plan.sites}
    miss = []
    for lid in sorted(plan.ep_by_attn):
        ly = by_attn[lid]
        norm = ly.post_attention_layernorm
        row = norm.__dict__.get(norm_hoist._ROW, {}).get(norm_hoist._WEIGHT)
        ops = operands_of(ly)
        if row is not None:
            ops = [norm_hoist._STACKS[row[0]]] + ops[1:]
        names = ("norm_w", "gate_w", "bias", "sh_w1", "sh_s1", "sh_w2", "sh_s2", "w13", "s13", "w2", "s2", "moves")
        miss += [f"layer {lid} {nm}" for nm, t in zip(names, ops) if id(t) not in ids]
    from vllm_torchtpu.layers.adapter import token_padding

    st = token_padding._padding_state
    if isinstance(st, token_padding.TokenPaddingState) and id(st.local_padding_mask) not in ids:
        miss.append("token padding mask")
    return miss
