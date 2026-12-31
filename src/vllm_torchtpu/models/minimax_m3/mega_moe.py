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
"""TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS: Kernel A on MiniMax-M3 decode steps.

A MoE decoder layer whose routed experts carry the TP-dense copy
(TPU_MOE_TP_DENSE_FP4_MAX_TOKENS) runs, on steps of up to ``n`` (<= 48)
tokens, everything after its attention as one Pallas call per rank
(kernels/experimental/mega_moe): the o_proj all-reduce, the residual add +
post-attention RMSNorm, the router, the shared expert's TP slice, the routed
experts on the TP slices and the final all-reduce. o_proj then returns its
partial (reduce_results off for those steps only). Larger steps keep the
served path unchanged.

Arming (`arm`, once after the Pallas all-reduce is armed, whose mesh and rank
the kernel uses) checks every layer the same way on every rank. The branch on
the token count is a shape guard (compilation.shape_variants hands buckets
between the traces), so both branches pass the module tensors the served path
reads in the order it first reads them: the op takes the served path's EP
expert weights and replica table too and ignores them. A warmup that still
refuses the hand-over (ShapeSpecializationError) means that order changed.

With TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS (the served split-e4m3 shared expert)
the kernel still computes the shared expert on bf16 activations: at least the
split's precision, not its bits.

TPU_MINIMAX_M3_MEGA_MOE_OPTS: kernel options (OPTIONS), each the same bits:
gate_pre casts the router weight under the first all-reduce; shot1 / shot2 run
the first / second all-reduce as one round (measured slower, j-bc81d93d); hier
runs both all-reduces in-kernel with the served two-level protocol on the
served TPU_TP_PALLAS_ALL_REDUCE_HIER_* rows, hier<N> from N padded rows (same
bits as the served two-level kernel there, not the flat one); wdma fetches the router and
shared-expert weights in-kernel at entry from HBM-pinned operands, under the
barrier and the first all-reduce, instead of XLA's serial VMEM operand copies
(c4 microbench j-7bc6a784: -1.4 / -2.3 / -2.0 us/layer at T8 / T16 / T24),
wdma_bar / wdma_ar1 start those DMAs after the barrier / under the first
all-reduce's first round instead (each waited right before its use);
gate_bf16 registers a bf16 copy of the router weight on each armed layer that
both the served router and the kernel read (persist_bf16_router). Call-overhead
options (M1, same bits): norank takes the rank from the device id (no rank
scalar-prefetch operand; the rank tensor stays in the op's operand list); sdb
skips the default device barrier ahead of the call (the kernel's own barrier
round still orders the ranks); dsc / dbc drop Mosaic's semaphore / bounds
checks. rtt runs the router's top-k with the experts on sublanes (its logits as two
expert-half dots; also in the MODE=ws programs' Kernel A, KA segment and EP tail); gcb
takes each expert's routing-weight column inside the expert body instead of at its DMA
issue (TP-dense experts; kernel.mega_moe router_t / gcol_body; both the same bits).
qkvn (not the same bits, see kernel.mega_moe qkv_next): on a Kernel A layer
whose next decoder layer also runs Kernel A, the call also applies that layer's
residual add + input RMSNorm and its qkv projection, chunk by chunk under the
second all-reduce's all-gather, and returns (next qkv, residual stream); the
next layer's attention starts from that qkv (attention.forward's qkv hook) and
the model loop takes the stream as the aux hidden state.

Numerics: both all-reduces and the residual are bitwise with the flat Pallas
all-reduce (within a bf16 ulp of the RH one, TPU_TP_PALLAS_ALL_REDUCE_RH_MIN_ROWS, and of the
two-level one, whose pair sums round twice: TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS); the routed experts
are the TP-dense body; the RMSNorm, router and shared expert follow the served
math (f32 norm, f32 logits, top-k ties to the lowest id, bf16 weights,
per-op bf16 rounding in the shared activation) but are not bit-identical to
XLA's fusions (tests/kernels/experimental/test_mega_moe_kernel.py).
"""

import contextlib
import re
from typing import Any

import jax
import jax.numpy as jnp
import torch
from jax.sharding import PartitionSpec as P

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

MAX_TOKENS: int = min(int(envs.TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS), 48)  # kernel.MAX_ROWS
OP_ATTR = "_mega_moe_op"
# qkvn: the armed layer whose Kernel A also runs the next layer's input norm + qkv projection, and that next layer.
NEXT_ATTR = "_mega_moe_next"
_OPS: dict = {}
_N_IN = 18
_START = 16  # operand index of the EP experts_start
_TRACED: set[int] = set()


def _layer_parts(layer: Any):
    moe = layer.block_sparse_moe
    runner = moe.experts
    return moe, runner, runner.routed_experts, moe.shared_experts


def _refusal(layer: Any, tp_size: int) -> str | None:
    from vllm_torchtpu.kernels.experimental.mega_moe import kernel as K
    from vllm_torchtpu.layers.adapter import moe_routing, moe_tp_dense

    if not getattr(layer, "is_moe_layer", False):
        return "dense layer"
    moe, runner, routed, shared = _layer_parts(layer)
    if not moe_tp_dense.active(routed):
        return "no TP-dense copy (TPU_MOE_TP_DENSE_FP4_MAX_TOKENS)"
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
    if envs.TPU_MINIMAX_M3_SP_E4M3_SHARED and envs.TPU_MINIMAX_M3_SP_MIN_TOKENS <= MAX_TOKENS:
        # The e4m3 shared expert only runs on SP steps (>= SP_MIN_TOKENS rows, an
        # e4m3 all-gather); Kernel A only runs at <= MAX_TOKENS rows and reads the
        # shared weights unchanged. They can share a layer as long as no step is both.
        return "TPU_MINIMAX_M3_SP_E4M3_SHARED with SP_MIN_TOKENS <= MEGA_MOE_MAX_TOKENS"
    gu, dn = shared.gate_up_proj, shared.down_proj
    for lin in (gu, dn):
        w, s = lin.weight, getattr(lin, "weight_scale", None)
        if w.dtype != torch.float8_e4m3fn or s is None or s.dim() != 1 or getattr(lin, "bias", None) is not None:
            return "shared expert linears are not e4m3 per-channel"
    if envs.TPU_MINIMAX_M3_FP8_W8A8_MAX_ROWS:
        return "shared expert W8A8 at small rows"
    g = moe.gate.weight
    if g.dtype != torch.float32 or g.dim() != 2:
        return "router weight is not f32"
    h = int(layer.post_attention_layernorm.weight.shape[0])
    if not K.supported(MAX_TOKENS, h, tp_size):
        return f"hidden {h} over {tp_size} ranks"
    return None


def _jax_body(n, statics, hier=None, axis=None, qkvn=None, stacked=False, shared_stacked=False):
    from vllm_torchtpu.kernels.experimental.mega_moe import mega_moe

    plus_one, gate_ek, topk, routed_scale, eps, bd2, opts = statics
    wdma_at = "ar1" if "wdma_ar1" in opts else "bar" if "wdma_bar" in opts else "entry"
    kw = dict(wdma=bool({"wdma", "wdma_bar", "wdma_ar1"} & set(opts)), wdma_at=wdma_at,
              gate_pre="gate_pre" in opts,
              ar_shot=(1 if "shot1" in opts else 0) | (2 if "shot2" in opts else 0),
              rank_axis=axis if "norank" in opts else None,
              copts=tuple(o for o in ("sdb", "dsc", "dbc") if o in opts),
              router_t="t" if "rtt" in opts else None, gcol_body="gcb" in opts)
    if shared_stacked:
        # XLA_STACKS=shared: gu_w / gu_s / dn_w / dn_s are the [L, ...] stacks, read at the layer row in-kernel.
        kw.update(shared_stacked=True)

    def body(x_attn, residual, rank, norm_w, gate_w, gu_w, gu_s, dn_w, dn_s, bias, is_padding,
             rx_table, w13, w2, w13s, w2s, start, *rest):
        del rx_table, w13, w2, w13s, w2s, start  # the served path's EP operands (graph input order)
        # TPU_MINIMAX_M3_MK_BACKBONE: the layer row, then tw / ts as [L, ...] stacks read at that row.
        layer, (tpd_w, tpd_s, *nxt) = (rest[0].reshape(-1)[0], rest[1:]) if stacked else (None, rest)
        nw = norm_w.astype(jnp.float32) + (1.0 if plus_one else 0.0)
        # is_padding is the step's whole mask buffer (`_padding`): its rows here.
        valid = jnp.logical_not(is_padding.reshape(-1)[:x_attn.shape[0]])
        qkv_next = None
        if qkvn is not None:
            plus_one2, eps2 = qkvn
            nw2, wq, sq = nxt
            qkv_next = (nw2.astype(jnp.float32) + (1.0 if plus_one2 else 0.0), wq, sq, eps2)
            # Trace time only (the path proof): the decode program carries the qkvn Kernel A at this size.
            logger.warning("[mega-moe] qkvn traced: Kernel A runs the next layer's input norm + qkv projection "
                           "(%d rows, qkv width %d)", x_attn.shape[0], wq.shape[1])
        # bd2 (TPU_MOE_TP_DENSE_FP4_BD2) is not binding here: Kernel A picks its expert body by shape
        # (kernel.mega_moe auto_bd2), both bodies giving the same bits.
        return mega_moe(x_attn, residual, nw, gate_w, bias, gu_w, gu_s, dn_w, dn_s, tpd_w, tpd_s, rank,
                        valid, n=n, topk=topk, routed_scale=routed_scale,
                        eps=eps, bd2=bd2, gate_ek=gate_ek, hier=hier, qkv_next=qkv_next, layer=layer, **kw)

    return body


def _build_op(mesh, n: int, statics: tuple, hier=None, qkvn=None):
    """qkvn = (next norm weight needs + 1, next norm eps) or None: the op takes the next layer's input-norm weight,
    qkv weight and qkv scale after the served operands and returns (next qkv, next residual).

    TPU_MINIMAX_M3_MK_BACKBONE (EP experts restacked, mkb_layout): the EP operands are the [L, ...] stacks and the
    op also takes the layer row right after experts_start, the order the served path reads them; both unread."""
    from vllm_torchtpu.layers.adapter import mkb_layout

    # TPU_MOE_TP_DENSE_STACK_NATIVE: tw / ts are the native [L, ...] stacks even with the EP experts per layer; the
    # stacked op's layer row is then the TP-dense row (_ep_operands)
    stacked = mkb_layout.has(mkb_layout.EP_GROUPS[0]) or mkb_layout.is_native(mkb_layout.KA_GROUPS[0])
    shared_stacked = mkb_layout.shared_stacked()
    assert stacked or not shared_stacked, "XLA_STACKS=shared needs the stacked EP layout (the layer row operand)"
    key = (id(mesh), n, statics, None if hier is None else (hier[0].tobytes(), *hier[1:]), qkvn) + (
        ("stacked",) if stacked else ()) + (("shared_stacked",) if shared_stacked else ())
    op = _OPS.get(key)
    if op is not None:
        return op
    from torch_tpu._internal import pallas

    axis = mesh.axis_names[0]
    spec = P(axis)
    # Every operand is this rank's tensor (sharded on axis 0) except the EP
    # start, a 0-d per-rank value the kernel never reads.
    specs = tuple(P() if i == _START else spec for i in range(_N_IN + 1 + (3 if qkvn else 0)))
    if stacked:
        # The layer row after experts_start, replicated like it.
        specs = specs[:_START + 1] + (P(),) + specs[_START + 1:]
    body = _jax_body(n, statics, hier, axis, qkvn, stacked, shared_stacked)
    sharded = jax.shard_map(body, mesh=mesh, in_specs=specs, out_specs=(spec, spec), check_vma=False)
    if stacked:
        return _build_stacked_op(mesh, key, sharded, specs, spec, qkvn is not None)
    if qkvn is not None:
        return _build_qkvn_op(mesh, key, sharded, specs, spec)

    # torch_tpu reads the operand types from these annotations.
    def fn(x_attn: jax.Array, residual: jax.Array, rank: jax.Array, norm_w: jax.Array, gate_w: jax.Array,
           gu_w: jax.Array, gu_s: jax.Array, dn_w: jax.Array, dn_s: jax.Array, bias: jax.Array,
           is_padding: jax.Array, rx_table: jax.Array, w13: jax.Array, w2: jax.Array, w13s: jax.Array,
           w2s: jax.Array, start: jax.Array, tpd_w: jax.Array, tpd_s: jax.Array) -> tuple[jax.Array, jax.Array]:
        return sharded(x_attn, residual, rank, norm_w, gate_w, gu_w, gu_s, dn_w, dn_s, bias, is_padding,
                       rx_table, w13, w2, w13s, w2s, start, tpd_w, tpd_s)

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(f"pallas::minimax_m3_mega_moe_{len(_OPS)}", fn, mesh=mesh,
                       input_partition_specs=specs, output_partition_specs=(spec, spec))
    op.register_fake(lambda x, r, *a: (torch.empty_like(x), torch.empty_like(r)))
    _OPS[key] = op
    return op


def _build_stacked_op(mesh, key, sharded, specs, spec, qkvn: bool):
    """The op over the stacked operands: one more input, the int32[1] layer row, after experts_start (replicated;
    mkb_layout.layer_id). The kernel reads tw / ts at that row; the EP stacks stay unread."""
    from torch_tpu._internal import pallas

    op_specs = specs
    if qkvn:
        # torch_tpu reads the operand types from these annotations.
        def fn(x_attn: jax.Array, residual: jax.Array, rank: jax.Array, norm_w: jax.Array, gate_w: jax.Array,
               gu_w: jax.Array, gu_s: jax.Array, dn_w: jax.Array, dn_s: jax.Array, bias: jax.Array,
               is_padding: jax.Array, rx_table: jax.Array, w13: jax.Array, w2: jax.Array, w13s: jax.Array,
               w2s: jax.Array, start: jax.Array, layer: jax.Array, tpd_w: jax.Array, tpd_s: jax.Array,
               nw2: jax.Array, wq: jax.Array, sq: jax.Array) -> tuple[jax.Array, jax.Array]:
            return sharded(x_attn, residual, rank, norm_w, gate_w, gu_w, gu_s, dn_w, dn_s, bias, is_padding,
                           rx_table, w13, w2, w13s, w2s, start, layer, tpd_w, tpd_s, nw2, wq, sq)

        name = f"pallas::minimax_m3_mega_moe_qkvn_stacked_{len(_OPS)}"
        fake = lambda x, r, *a: (x.new_empty((x.shape[0], a[-2].shape[1])), torch.empty_like(r))  # noqa: E731
    else:
        def fn(x_attn: jax.Array, residual: jax.Array, rank: jax.Array, norm_w: jax.Array, gate_w: jax.Array,
               gu_w: jax.Array, gu_s: jax.Array, dn_w: jax.Array, dn_s: jax.Array, bias: jax.Array,
               is_padding: jax.Array, rx_table: jax.Array, w13: jax.Array, w2: jax.Array, w13s: jax.Array,
               w2s: jax.Array, start: jax.Array, layer: jax.Array, tpd_w: jax.Array,
               tpd_s: jax.Array) -> tuple[jax.Array, jax.Array]:
            return sharded(x_attn, residual, rank, norm_w, gate_w, gu_w, gu_s, dn_w, dn_s, bias, is_padding,
                           rx_table, w13, w2, w13s, w2s, start, layer, tpd_w, tpd_s)

        name = f"pallas::minimax_m3_mega_moe_stacked_{len(_OPS)}"
        fake = lambda x, r, *a: (torch.empty_like(x), torch.empty_like(r))  # noqa: E731

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(name, fn, mesh=mesh, input_partition_specs=op_specs, output_partition_specs=(spec, spec))
    op.register_fake(fake)
    _OPS[key] = op
    return op


def _build_qkvn_op(mesh, key, sharded, specs, spec):
    from torch_tpu._internal import pallas

    # torch_tpu reads the operand types from these annotations.
    def fn(x_attn: jax.Array, residual: jax.Array, rank: jax.Array, norm_w: jax.Array, gate_w: jax.Array,
           gu_w: jax.Array, gu_s: jax.Array, dn_w: jax.Array, dn_s: jax.Array, bias: jax.Array,
           is_padding: jax.Array, rx_table: jax.Array, w13: jax.Array, w2: jax.Array, w13s: jax.Array,
           w2s: jax.Array, start: jax.Array, tpd_w: jax.Array, tpd_s: jax.Array, nw2: jax.Array, wq: jax.Array,
           sq: jax.Array) -> tuple[jax.Array, jax.Array]:
        return sharded(x_attn, residual, rank, norm_w, gate_w, gu_w, gu_s, dn_w, dn_s, bias, is_padding,
                       rx_table, w13, w2, w13s, w2s, start, tpd_w, tpd_s, nw2, wq, sq)

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(f"pallas::minimax_m3_mega_moe_qkvn_{len(_OPS)}", fn, mesh=mesh,
                       input_partition_specs=specs, output_partition_specs=(spec, spec))
    op.register_fake(lambda x, r, *a: (x.new_empty((x.shape[0], a[-2].shape[1])), torch.empty_like(r)))
    _OPS[key] = op
    return op


OPTIONS = ("gate_pre", "shot1", "shot2", "wdma", "wdma_bar", "wdma_ar1", "hier", "gate_bf16", "norank", "sdb", "dsc",
           "dbc", "qkvn", "rtt", "gcb")


def persist_bf16_router(moe: Any) -> None:
    """gate_bf16: register the bf16 copy of the router weight on the gate (moe.ROUTER_BF16). The layer's served
    router (MiniMaxM3MoE._router_logits) and Kernel A both read it, so the two decode subgraphs keep the same
    operand list; the served logits keep their bits (default-precision f32 matmul rounds the weight to bf16)."""
    from vllm_torchtpu.models.minimax_m3.moe import ROUTER_BF16

    g = moe.gate.weight
    moe.gate.register_buffer(ROUTER_BF16, g.detach().to(torch.bfloat16), persistent=False)


def router_weight(moe: Any) -> torch.Tensor:
    """The router operand Kernel A takes: the bf16 copy when gate_bf16 registered one, else the f32 weight."""
    from vllm_torchtpu.models.minimax_m3.moe import ROUTER_BF16

    w16 = moe.gate._buffers.get(ROUTER_BF16)
    return moe.gate.weight if w16 is None else w16


def options() -> tuple[str, ...]:
    """TPU_MINIMAX_M3_MEGA_MOE_OPTS ("," or "+" separated) as a sorted tuple; an unknown name raises."""
    # "," or "+" separated ("+" fits inside a comma-separated env list such as a recipe's EXTRA_SERVER_ENV).
    raw = [o.strip() for o in re.split(r"[,+]", envs.TPU_MINIMAX_M3_MEGA_MOE_OPTS) if o.strip()]
    bad = [o for o in raw if o not in OPTIONS and not (o.startswith("hier") and o[4:].isdigit())]
    if bad:
        raise ValueError(f"TPU_MINIMAX_M3_MEGA_MOE_OPTS: unknown {bad}; known {OPTIONS}")
    return tuple(sorted(set(raw)))


def arm(model: torch.nn.Module) -> int:
    """Arm every qualifying MoE decoder layer; returns the count. Needs the
    Pallas all-reduce armed on a rank-ordered mesh (its mesh and rank)."""
    if MAX_TOKENS <= 0:
        return 0
    from vllm.distributed import get_tp_group

    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.layers.adapter import moe_tp_dense
    from vllm_torchtpu.models.minimax_m3 import norm_hoist
    from vllm_torchtpu.models.minimax_m3.model import MiniMaxM3DecoderLayer

    tp = get_tp_group()
    armed = pallas_all_reduce.armed_for(tp.ranks)
    if armed is None or not armed.rank_ordered:
        logger.warning("[mega-moe] TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS ignored: the Pallas TP all-reduce is not "
                       "armed on a rank-ordered mesh (TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES)")
        return 0
    # The served all-reduce's two-level range (TPU_TP_PALLAS_ALL_REDUCE_HIER_*): Kernel A runs the same protocol
    # in-kernel there, so its all-reduces keep the served bits.
    # Only with the "hier" / "hier<N>" option (hier<N>: from N padded rows, in the served mode or "full").
    hier = None
    opts = options()
    hopt = [o for o in opts if o.startswith("hier")]
    if hopt:
        tab = pallas_all_reduce._hier_table(armed.mesh, tp.world_size, 0)
        if tab is not None and hopt[0] == "hier" and envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS > 0:
            hier = (tab, envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE, max(envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MIN_ROWS, 1),
                    envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_ROWS)
        elif tab is not None and hopt[0] != "hier":
            hier = (tab, envs.TPU_TP_PALLAS_ALL_REDUCE_HIER_MODE or "full", int(hopt[0][4:]), 48)
    count, reasons = 0, {}
    for layer in model.modules():
        if not isinstance(layer, MiniMaxM3DecoderLayer):
            continue
        why = _refusal(layer, tp.world_size)
        if why is not None:
            reasons[why] = reasons.get(why, 0) + 1
            continue
        moe, runner, routed, _ = _layer_parts(layer)
        norm = layer.post_attention_layernorm
        g = moe.gate.weight
        h = int(norm.weight.shape[0])
        statics = (getattr(norm, norm_hoist._WEIGHT, None) is None, int(g.shape[1]) == h,
                   int(routed.top_k if hasattr(routed, "top_k") else runner.moe_config.experts_per_token),
                   float(routed.routed_scaling_factor), float(norm.variance_epsilon), bool(moe_tp_dense.BD2),
                   options())
        layer.__dict__[OP_ATTR] = _build_op(armed.mesh, tp.world_size, statics, hier)
        layer.__dict__["_mega_moe_statics"] = statics
        if "gate_bf16" in opts:
            persist_bf16_router(moe)
        count += 1
    logger.warning("[mega-moe] TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS=%d: Kernel A armed on %d layers%s%s (opts %s)",
                   MAX_TOKENS, count, f" (not armed: {reasons})" if reasons else "",
                   f" (two-level all-reduce {hier[1]} on {hier[2]}..{hier[3]} rows)" if hier else "",
                   ",".join(options()) or "-")
    if "qkvn" in opts:
        _arm_qkvn(model, armed.mesh, tp.world_size, hier)
    return count


def _qkvn_refusal(layer: Any, nxt: Any, hier) -> str | None:
    """Why layer's Kernel A cannot also run nxt's input norm + qkv projection (None: it can)."""
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    if OP_ATTR not in nxt.__dict__:
        return "next layer has no Kernel A (last MoE layer or not armed)"
    if hier is not None:
        return "two-level all-reduce (qkvn overlaps the flat all-gather)"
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


def _arm_qkvn(model: torch.nn.Module, mesh, n: int, hier) -> int:
    """qkvn: every Kernel A layer whose next decoder layer also runs Kernel A takes that layer's input norm and qkv
    projection into its epilogue (NEXT_ATTR); returns the count."""
    from vllm_torchtpu.models.minimax_m3 import norm_hoist
    from vllm_torchtpu.models.minimax_m3.model import MiniMaxM3DecoderLayer

    count, reasons = 0, {}
    for mod in model.modules():
        layers = getattr(mod, "layers", None)
        if not isinstance(layers, torch.nn.ModuleList):
            continue
        layers = [ly for ly in layers if isinstance(ly, MiniMaxM3DecoderLayer)]
        for layer, nxt in zip(layers, layers[1:]):
            if OP_ATTR not in layer.__dict__:
                continue
            why = _qkvn_refusal(layer, nxt, hier)
            if why is not None:
                reasons[why] = reasons.get(why, 0) + 1
                continue
            norm = nxt.input_layernorm
            qkvn = (getattr(norm, norm_hoist._WEIGHT, None) is None, float(norm.variance_epsilon))
            layer.__dict__[OP_ATTR] = _build_op(mesh, n, layer.__dict__["_mega_moe_statics"], None, qkvn)
            layer.__dict__[NEXT_ATTR] = nxt
            count += 1
    logger.warning("[mega-moe] qkvn: Kernel A runs the next layer's input norm + qkv projection on %d layers%s",
                   count, f" (not on: {reasons})" if reasons else "")
    return count


def unlink_qkvn(layer: Any, mesh, n: int) -> None:
    """Drops the layer's qkvn link (NEXT_ATTR) and rebuilds its Kernel A op without it (a qkvn layer had no
    two-level all-reduce: _qkvn_refusal), so its steps return (MoE output, residual) again."""
    layer.__dict__.pop(NEXT_ATTR)
    layer.__dict__[OP_ATTR] = _build_op(mesh, n, layer.__dict__["_mega_moe_statics"], None)


def folds_next_qkv(layer: Any, num_tokens: int) -> bool:
    """Whether this layer's Kernel A step returns (next layer's qkv, residual stream) (qkvn); a shape guard."""
    return NEXT_ATTR in layer.__dict__ and applies(layer, num_tokens)


def applies(layer: Any, num_tokens: int) -> bool:
    """Whether this layer runs Kernel A on a step of `num_tokens` tokens (a
    shape guard in the trace)."""
    return OP_ATTR in layer.__dict__ and 0 < num_tokens <= MAX_TOKENS


@contextlib.contextmanager
def _o_proj_partial(layer: Any):
    o_proj = layer.self_attn.o_proj
    saved = o_proj.reduce_results
    o_proj.reduce_results = False
    try:
        yield
    finally:
        o_proj.reduce_results = saved


def _padding(num_tokens: int, device) -> torch.Tensor:
    """The step's padding mask, at least `num_tokens` rows (the body takes
    the first `num_tokens`).

    The whole buffer goes to the op unsliced: a slice would be a graph node
    ahead of the op, moving the buffer's first use (and so its place in the
    split subgraph's input list) ahead of the norm weight, where the served
    path first reads it after the correction bias. The traces of a compile
    range then differ and shape_variants refuses the bucket hand-over."""
    from vllm_torchtpu.layers.adapter import token_padding

    state = token_padding._padding_state
    if state is not None and envs.TPU_MOE_NVFP4_SKIP_PADDED and envs.TPU_MOE_SKIP_PADDED_TOKENS:
        return state.local_padding_mask
    return torch.zeros((num_tokens,), dtype=torch.bool, device=device)


def _note_use(hidden_states: torch.Tensor) -> None:
    """Log the first use of each step size. Dynamo cannot trace logging calls
    (and int() of a symbolic size would specialize it), so this is a no-op
    inside a compiled region and only logs when forward runs eagerly."""
    if torch.compiler.is_compiling():
        return
    t = int(hidden_states.shape[0])
    if t not in _TRACED:
        _TRACED.add(t)
        logger.info("[mega-moe] Kernel A in use: first eager call of a %d-token step (cap %d)", t, MAX_TOKENS)


def forward(layer: Any, positions: torch.Tensor, hidden_states: torch.Tensor | None, residual: torch.Tensor,
            index_reuse: dict | None, qkv: torch.Tensor | None = None,
            mkb_step: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The decoder layer after its input norm, on a Kernel A step: attention
    with the o_proj partial, then the op. Returns (MoE output, residual), or
    (next layer's qkv, residual stream) when the layer folds the next input
    norm + qkv projection (qkvn). ``qkv`` (hidden_states None): this layer's
    qkv, computed by the previous layer's Kernel A."""
    from vllm.distributed import get_tp_group

    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.layers.adapter import mkb_layout, moe_redundant, moe_tp_dense
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    _note_use(hidden_states if qkv is None else qkv)
    with _o_proj_partial(layer):
        if mkb_step is not None:
            # TPU_MINIMAX_M3_MK_BACKBONE_MODE=attn: the attention chain as one MKB call (the o_proj partial).
            partial = layer.self_attn(positions, hidden_states, qkv=qkv, mkb_step=mkb_step)
        elif qkv is not None:
            partial = layer.self_attn(positions, None, index_reuse, qkv=qkv)
        elif index_reuse is None:
            partial = layer.self_attn(positions, hidden_states)
        else:
            partial = layer.self_attn(positions, hidden_states, index_reuse)
    moe, runner, routed, shared = _layer_parts(layer)
    norm = layer.post_attention_layernorm
    # Operands in the order the served path first reads them (module docstring).
    rank = pallas_all_reduce.armed_rank(get_tp_group().ranks)
    norm_w = norm_hoist.hoisted_weight(norm)
    if norm_w is None:
        norm_w = norm.weight
    gu, dn = shared.gate_up_proj, shared.down_proj
    is_padding = _padding(partial.shape[0], partial.device)
    # The replica table the served path's to_physical reads (_rx_moves under
    # TPU_MOE_REPLICA_ASSIGN_MOVES): another buffer changes the input list.
    rx = moe_redundant.served_table(routed)
    if rx is None:
        rx = torch.zeros((1,), dtype=torch.int32, device=partial.device)
    start = getattr(routed, "_experts_start", None)
    if start is None:
        start = torch.zeros((), dtype=torch.int32, device=partial.device)
    nxt_ops = ()
    nxt = layer.__dict__.get(NEXT_ATTR)
    if nxt is not None:
        # The next layer's tensors in the order its served input norm + qkv_proj first read them.
        nn2 = nxt.input_layernorm
        nw2 = norm_hoist.hoisted_weight(nn2)
        lin = nxt.self_attn.qkv_proj
        nxt_ops = (nn2.weight if nw2 is None else nw2, lin.weight, lin.weight_scale)
    return layer.__dict__[OP_ATTR](
        partial, residual, rank, norm_w, router_weight(moe), *mkb_layout.shared_operands(gu, dn),
        moe.e_score_correction_bias, is_padding, rx, *_ep_operands(routed, start), *moe_tp_dense.operands(routed),
        *nxt_ops)


def _ep_operands(routed: Any, start: torch.Tensor) -> tuple:
    """The served path's EP operands (Kernel A ignores them), read at the op call: (w13, w2, w13 scale, w2 scale,
    experts_start), or under TPU_MINIMAX_M3_MK_BACKBONE the [L, ...] stacks, experts_start and the layer row
    (mkb_layout), in the order apply_monolithic reads them."""
    from vllm_torchtpu.layers.adapter import mkb_layout

    mkb_row = mkb_layout.ep_row(routed)
    if mkb_row is None and mkb_layout.ka_row(routed) is not None:
        # TPU_MOE_TP_DENSE_STACK_NATIVE with the EP experts per layer: the layer's own EP tensors, then the row the
        # kernel reads tw / ts at (layer_operand: the module's only rows are the TP-dense ones)
        return (routed.w13_weight, routed.w2_weight, routed.w13_weight_scale, routed.w2_weight_scale, start,
                mkb_layout.layer_operand(routed))
    if mkb_row is None:
        return (routed.w13_weight, routed.w2_weight, routed.w13_weight_scale, routed.w2_weight_scale, start)
    return (*mkb_layout.ep_operands(routed), start, mkb_layout.layer_operand(routed))
