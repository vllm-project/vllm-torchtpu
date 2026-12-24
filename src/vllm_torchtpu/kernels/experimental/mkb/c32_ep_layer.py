# SPDX-License-Identifier: Apache-2.0
"""MKB c32 Tier B: one c32 decode layer (split attention + o_proj + the EP MoE block) as ONE parent call per rank.

c32_layer.c32_split_layer runs the attention stages and the in-kernel o_proj; this module's EpTail is its tail stage:
Kernel A's body with the EP routed experts (mkb.ep_layer: AR1 of the o_proj partial -> residual add + Gemma RMSNorm
-> router -> shared expert -> EP routed experts with the c32 served deltas (ep_routed: bf16-pair scales, moves refine,
skip padded) -> bf16(shared + routed) -> AR2). Outputs (moe_out [T, H] after AR2, new residual [T, H]).

Overlap: the router / shared-expert weights (gate f32 [E, H], w1 e4m3 [H, 2 Is], w2 e4m3 [Is, H]) are DMA'd into the
parent's VMEM from the layer entry (under the attention stages; Kernel A only waits them, mega_moe.PRESTAGE), and the
small operands (residual, norm / bias / scales, row mask) likewise. The expert weights stream inside the routed
experts (gmm_decode_stream slots) as served.

Numerics: the routed experts and the replica moves are the served bits; the RMSNorm / router / shared-expert matmuls
and the all-reduces are Kernel A's (the EP segment's forms, as c16): behind its flag + GSM.

Buckets: the in-kernel o_proj buckets (T <= TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS); above, the served o_proj widens
after the call, so the tail cannot follow it in the same call.
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk
from vllm_torchtpu.kernels.experimental.mkb import c32_layer, ep_layer, stage
from vllm_torchtpu.kernels.experimental.mkb.layer import barrier

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32

# operand order of EpTail.operands
_SMALL = ("res", "nw", "bias", "mask", "s1", "s2")   # staged into VMEM at entry
_PRE = ("gate", "w1s", "w2s")                         # Kernel A's prestaged weights (parent VMEM)
_EP = ("w13", "s13", "w2", "s2", "moves")             # the routed experts' HBM refs


@dataclasses.dataclass(frozen=True)
class EpTail:
    ep: object                 # ep_layer.EpMoe
    operands: tuple
    scratch: tuple
    out_shapes: tuple
    ka_scratch: tuple
    vmem_scoped: int
    prestage: str = "entry"    # entry | none (Kernel A issues its own weight DMAs)
    reuse_ow: bool = False     # the routed experts' gathered rows in the o_proj weight's buffer (spare)
    has_tab: bool = False      # hier / RH all-reduce: its layout table (last operand) -> SMEM at entry -> Kernel A lead
    overlap: object = None     # ep_routed.overlap_knobs spec (None = MKB_EP_OVERLAP)

    def start(self, ins, scr):
        small_h, pre_h = ins[:len(_SMALL)], ins[len(_SMALL):len(_SMALL) + len(_PRE)]
        small_v, pre_v, sem = scr[:len(_SMALL)], scr[len(_SMALL):len(_SMALL) + len(_PRE)], scr[-2]
        scp = [pltpu.make_async_copy(s, d, sem.at[i]) for i, (s, d) in enumerate(zip(small_h, small_v))]
        if self.has_tab:  # the AR layout table (HBM i32) -> SMEM; waited with the small operands
            scp.append(pltpu.make_async_copy(ins[-1], scr[len(_SMALL) + len(_PRE)], sem.at[len(_SMALL) + len(_PRE)]))
        for c in scp:
            c.start()
        pcp = []
        if self.prestage == "entry":
            pcp = [pltpu.make_async_copy(s, d, sem.at[len(_SMALL) + i]) for i, (s, d) in enumerate(zip(pre_h, pre_v))]
            for c in pcp:
                c.start()
        return scp, pcp

    def run(self, xa_v, ins, outs, scr, st, spare=None):
        scp, pcp = st
        n_s, n_p = len(_SMALL), len(_PRE)
        small_v, pre_v, bar = scr[:n_s], scr[n_s:n_s + n_p], scr[-1]
        pre_h, ep_h = ins[n_s:n_s + n_p], ins[n_s + n_p:n_s + n_p + len(_EP)]
        tab_v = scr[n_s + n_p] if self.has_tab else None
        for c in scp:
            c.wait()
        res_v, nw_v, bi_v, mk_v, s1_v, s2_v = small_v
        w13, s13, w2, s2, mv = ep_h
        x_buf = None
        if self.reuse_ow:  # e4m3 [Hl D, H] -> bf16 [Hl D / 2, H]; the stream's lhs rows [rows16, H]
            m = pl.cdiv(self.ep.geom.rows, 16) * 16
            x_buf = spare.bitcast(BF16).at[pl.ds(0, m)]
        hook = ep_layer.routed_hook(self.ep, w13, s13, w2, s2, mv, x_buf=x_buf, ovl=self.overlap)
        kern = functools.partial(self.ep.ka_parts.kern, routed=hook)
        ops = [xa_v, res_v, nw_v, bi_v, mk_v, s1_v, s2_v, *pre_h, None, None]
        mo_out, res_out = outs
        if pcp:
            mk.PRESTAGE[0] = {"w": (tuple(pre_v), pcp)}
        try:
            with barrier(mk, bar.at[0]):
                stage.run(kern, ops, [stage.ToVmem(mo_out), stage.ToVmem(res_out)], self.ka_scratch,
                          lead=(None, tab_v))
        finally:
            mk.PRESTAGE[0] = None


def ep_tail(ep, res, norm_w, bias, sh_s1, sh_s2, gate_w, sh_w1, sh_w2, w13, s13, w2, s2, moves, *, valid=None,
            prestage="entry", reuse_ow=False, ow_bytes=0, tab=None, overlap=None):
    """The EpTail of one layer: res [T, H] bf16 (the residual into the layer's MoE add), the layer's MoE-block
    weights (as ep_layer.ep_moe), per-layer expert weights [G, ...] and moves [2 * num_moves]."""
    t, h = res.shape
    e = gate_w.shape[0]
    is2 = sh_w1.shape[1]
    mask = jnp.ones((t, 1), F32) if valid is None else (jnp.arange(t)[:, None] < valid).astype(F32)
    small = (res, norm_w.reshape(1, h).astype(F32), bias.reshape(1, e).astype(F32), mask,
             sh_s1.reshape(1, -1).astype(F32), sh_s2.reshape(1, h).astype(F32))
    operands = (*small, gate_w, sh_w1, sh_w2, w13, s13, w2, s2, moves.astype(I32))
    has_tab = ep.hier is not None
    if has_tab:
        assert tab is not None, "ep_tail: the hier / RH all-reduce needs its layout table"
        tab = jnp.asarray(tab, I32)
        operands += (tab,)
    ksc = list(ep.ka_parts.scratch)
    pre_shapes = [(e, h), (h, is2), (is2 // 2, h)]
    pre_specs = []
    if prestage == "entry":  # Kernel A's own wdma weight scratch (ahead of its 4 + 1 DMA semaphores) -> stand-ins
        idx = (len(ksc) - 8, len(ksc) - 7, len(ksc) - 6)
        got = [tuple(ksc[i].shape) for i in idx]
        assert got == pre_shapes, (got, pre_shapes)
        pre_specs = [ksc[i] for i in idx]
        for i in idx:
            ksc[i] = pltpu.VMEM((8, 128), BF16)
    else:
        pre_specs = [pltpu.VMEM((8, 128), BF16)] * 3
    scratch = ([pltpu.VMEM(tuple(x.shape), x.dtype) for x in small] + list(pre_specs)
               + ([pltpu.SMEM(tuple(tab.shape), I32)] if has_tab else [])
               + [pltpu.SemaphoreType.DMA((len(_SMALL) + len(_PRE) + int(has_tab),)),
                  pltpu.SemaphoreType.REGULAR((1,))])
    out_shapes = (jax.ShapeDtypeStruct((t, h), BF16), jax.ShapeDtypeStruct((t, h), BF16))
    pre_bytes = c32_layer._bytes(pre_specs) if prestage == "entry" else 0
    m = pl.cdiv(ep.geom.rows, 16) * 16
    reuse_ow = bool(reuse_ow) and m * h * 2 <= ow_bytes
    scoped = ep.ka_parts.vmem_used + ep.sparts["vmem_bytes"] - pre_bytes + 2 * t * h * 2 - (m * h * 2 if reuse_ow else 0)
    return EpTail(ep=ep, operands=operands, scratch=tuple(scratch), out_shapes=out_shapes, ka_scratch=tuple(ksc),
                  vmem_scoped=int(scoped), prestage=prestage, reuse_ow=reuse_ow, has_tab=has_tab, overlap=overlap)


def c32_split_ep_layer(plan, meta, qkv, cos_sin, qk_tab, kv, idx, sc, o_w, o_s, s_table, me, res, norm_w, bias,
                       sh_s1, sh_s2, gate_w, sh_w1, sh_w2, w13, s13, w2, s2, moves, *, row0, geom, num_experts,
                       local, groups, refine=1, skip_padded=True, valid=None, chunk=1536, slots=3,
                       prestage="entry", reuse_ow=None, interpret=False, alias_caches=None, ar=None, ar_tab=None,
                       overlap=None, rank_axis="x", topk=4, routed_scale=2.0, eps=1e-6):
    """c32_split_layer's attention + o_proj, then the EP MoE block, in one call. Returns
    (moe_out [T, H] bf16 after AR2, new residual [T, H] bf16, kv, idx, sc). w13 / s13 / w2 / s2 this layer's EP
    expert weights ([G, ...]; s13 / s2 f32 or bf16 pairs), moves [2 * num_moves] i32.
    ar: Kernel A's all-reduce form, as ep_layer.ep_moe: None / "flat" | "hier_full" | "hier_ag" | "rh_bf16[@p]" |
    "rh_i8[@p]" | "rh_i8rs[@p]", with ar_tab its layout table (tp_all_reduce_hier / tp_all_reduce_rh.layout_table).
    No qkvn here, so the hier / RH forms are allowed. overlap: ep_routed.overlap_knobs spec (None = MKB_EP_OVERLAP)."""
    t, h = res.shape
    form = None
    if ar not in (None, "flat"):
        if ar_tab is None:
            raise ValueError(f"c32_split_ep_layer: ar={ar!r} needs ar_tab")
        form = ar[5:] if ar.startswith("hier_") else ar
        if not ar.startswith("hier_") and mk.rh_form(ar) is None:
            raise ValueError(f"c32_split_ep_layer: unknown ar form {ar!r}")
    ep = ep_layer.ep_stage(n=geom.n, t=t, h=h, f=w2.shape[1], e=gate_w.shape[0], is2=sh_w1.shape[1],
                           num_experts=num_experts, local=local, groups=groups, num_moves=moves.shape[-1] // 2,
                           rank_axis=rank_axis, topk=topk, routed_scale=routed_scale, eps=eps, chunk=chunk, slots=slots, gate_dtype=gate_w.dtype, sw_dtype=sh_w1.dtype,
                           scale_pairs=s13.dtype == I32, refine=refine, skip_padded=skip_padded,
                           hier=form, interpret=interpret, overlap=overlap)
    if reuse_ow is None:  # T96: the scoped gathered-rows buffer would not fit (AOT 2.2 MiB over)
        reuse_ow = t >= 96
    tail = ep_tail(ep, res, norm_w, bias, sh_s1, sh_s2, gate_w, sh_w1, sh_w2, w13, s13, w2, s2, moves, valid=valid,
                   prestage=prestage, reuse_ow=reuse_ow, ow_bytes=o_w.size * o_w.dtype.itemsize,
                   tab=ar_tab if form is not None else None, overlap=overlap)
    return c32_layer.c32_split_layer(plan, meta, qkv, cos_sin, qk_tab, kv, idx, sc, o_w, o_s, s_table, me,
                                     row0=row0, geom=geom, interpret=interpret, alias_caches=alias_caches,
                                     tail=tail)
