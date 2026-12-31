# SPDX-License-Identifier: Apache-2.0
"""The whole-step program's Kernel A segment (c16: layers 3..25 TP-dense fp4 MoE, 26..59 EP): Kernel A's own body
(AR1 -> add + Gemma RMSNorm -> router -> shared expert -> TP-dense fp4 routed experts -> AR2 + qkvn) on the layer's
rows of the [L_ka, E, ...] tw / ts stacks, inside ws_period next to the EP layers (ws_period_call(ka=KaSeg)).

  ka_stage(...)  -> KaSeg (Kernel A parts, routed off, + the program layer range that runs them)
  ka_moe(...)    one KA layer's MoE block as its own call on the same parts (the per-layer reference of the period
                 program: the MODE=full layers_call KA body, ka_parts.kern through stage.run, gate / shared weights
                 DMA'd in-kernel (wdma), tw / ts read in HBM, the next layer's qkv in AR2 (qkvn))

Numerics: the KA layers' bits are Kernel A's (the c16 MODE=full KA layers' bits); qkvn_late only moves the qkv
weight's VMEM into a scope after the routed experts (same bits).
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk
from vllm_torchtpu.kernels.experimental.mkb import stage

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
# Kernel A operand vector slots of the TP-dense expert stacks (tw, ts) and their stack names
TW_SLOT, TS_SLOT = 10, 11
KA_NAMES = ("tw", "ts")


@dataclasses.dataclass(frozen=True)
class KaSeg:
    """The Kernel A segment of a ws program: program layers lay in [lo, hi) run Kernel A with its TP-dense routed
    experts (parts built routed off); every other layer runs the EP / TP tail. The KA tw / ts stacks are read at
    Period.row("tw" / "ts", lay)."""
    parts: object
    lo: int
    hi: int
    hier: object = None

    def has(self, lay):
        return jnp.logical_and(lay >= self.lo, lay < self.hi)


def ka_stage(*, n, t, h, e, is2, rows, srows, f2, lo, hi, rank_axis, topk=4, routed_scale=2.0, eps=1e-6, slots=3,
             act="swigluoai", nq=0, qkvn_eps=1e-6, gate_dtype=BF16, w_dtype=jnp.float4_e2m1fn,
             sw_dtype=jnp.float8_e4m3fn, hier=None, copts=frozenset(), interpret=False, router_prec="bf16",
             qkvn_late=True, router_t=None, gcol_body=False):
    """Kernel A parts as the c16 MODE=full KA layers build them (mkb_backbone._ka_parts with gate_bf16 + norank + wdma
    + qkvn; copts e.g. {"dsc"}), with qkvn_late (the qkv weight in a scope after the routed experts: same bits, frees
    the persistent [H, Nq] e4m3 the attention persist of a ws program has no room for). rows / srows / f2: the tw / ts
    record shape [E, rows, f2] / [E, srows, f2]."""
    mp = mk.padded_rows(t)
    assert mp == t, "KA segment: T a multiple of the row alignment"
    assert nq > 0, "KA segment: qkvn (the carry is the next layer's qkv)"
    if mk.rh_form(hier) is not None:
        hier = mk.rh_normalize(hier, mp, h, n)
    bd2_ok = (h // mk.QB) % 2 == 0 and f2 // 2 // mk.QB >= 2
    bd2 = bool(mp >= mk.AUTO_BD2_MIN_ROWS and mp % mk.ROW_PACK != 0) and bd2_ok
    parts = mk._build(n, mp, h, e, topk, int(is2), int(rows), int(srows), int(f2), int(slots), float(eps),
                      float(routed_scale), True, router_prec, bd2, False, None, act, jnp.dtype(gate_dtype),
                      jnp.dtype(w_dtype), jnp.dtype(sw_dtype), bool(interpret), None, hier, 1, True, 0, False, None, 1,
                      rank_axis, frozenset(copts), False, "entry", int(nq), float(qkvn_eps), parts=True,
                      qkvn_late=bool(qkvn_late), router_t=router_t, gcol_body=bool(gcol_body))
    return KaSeg(parts=parts, lo=int(lo), hi=int(hi), hier=hier)


def _parent(l0_s, *refs, ka, qkvn):
    tab_s = None
    if ka.hier:
        tab_s, *refs = refs
    (xa, res0, nw, bias, mask, s1, s2, gw, w1s, w2s, tw, ts), refs = refs[:12], refs[12:]
    nxt, (out, resout) = (refs[:3], refs[3:]) if qkvn else ((), refs)
    parts = ka.parts
    hbm_kind = [s is not None and getattr(s, "memory_space", None) in (pltpu.HBM, pl.ANY) for s in parts.in_specs]
    l0 = l0_s[0]
    ops = [xa, res0, nw, bias, mask, s1, s2, gw, w1s, w2s, tw.at[l0], ts.at[l0], *nxt]
    ops = [o if (o is None or hbm_kind[i]) else stage.ToVmem(o) for i, o in enumerate(ops)]
    stage.run(parts.kern, ops, [stage.ToVmem(out), stage.ToVmem(resout)], parts.scratch, lead=(None, tab_s))


def ka_moe(xa, residual, norm_w, gate_w, bias, sh_w1, sh_s1, sh_w2, sh_s2, tw, ts, layer, *, n, rank_axis, topk=4,
           routed_scale=2.0, eps=1e-6, slots=3, qkv_next=None, qkvn_eps=1e-6, ar=None, ar_tab=None, copts=frozenset(),
           interpret=False, qkvn_late=False, valid=None, router_t=None, gcol_body=False):
    """One KA layer's MoE block per rank under shard_map over the 1-D TP mesh (the period program's per-layer
    reference). xa [T, H] bf16 (o_proj partial), residual [T, H] bf16; norm_w [H], gate_w [E, H] (bf16: the c16
    gate_bf16 router), bias [E]; shared expert sh_w1 [H, 2 Is] e4m3, sh_s1 [2 Is], sh_w2 [Is, H] e4m3, sh_s2 [H];
    tw [L, E, rows, f2] fp4, ts [L, E, srows, f2] f32 stacks read at layer (traced ok); qkv_next = (nw2 [H],
    wq [H, Nq] e4m3, sq [Nq]). ar: "flat" / None or a hier / rh form with ar_tab (as ep_layer.ep_moe).
    qkvn_late False (default): the MODE=full KA build (the qkv weight in Kernel A's own scratch).
    valid: rows [valid, T) are padding (Kernel A's row mask zeroes their router weights; TPU_MKB_WS_VALID_MASK).
    Returns (next layer's qkv [T, Nq], next residual [T, H])."""
    assert qkv_next is not None, "ka_moe: qkvn only (the period program's KA layers carry the next qkv)"
    form, tab = None, None
    if ar not in (None, "flat"):
        assert ar_tab is not None, f"ka_moe: ar={ar!r} needs ar_tab"
        form, tab = (ar[5:] if ar.startswith("hier_") else ar), ar_tab
    t, h = xa.shape
    e = gate_w.shape[0]
    nw2, wq, sq = qkv_next
    nq = wq.shape[1]
    ka = ka_stage(n=n, t=t, h=h, e=e, is2=sh_w1.shape[1], rows=tw.shape[2], srows=ts.shape[2], f2=tw.shape[3], lo=0,
                  hi=1, rank_axis=rank_axis, topk=topk, routed_scale=routed_scale, eps=eps, slots=slots, nq=nq,
                  qkvn_eps=qkvn_eps, gate_dtype=gate_w.dtype, w_dtype=tw.dtype, sw_dtype=sh_w1.dtype, hier=form,
                  copts=copts, interpret=interpret, qkvn_late=qkvn_late, router_t=router_t, gcol_body=gcol_body)
    mask = jnp.ones((t, 1), F32) if valid is None else (jnp.arange(t)[:, None] < valid).astype(F32)
    ops = (xa, residual, norm_w.reshape(1, h).astype(F32), bias.reshape(1, e).astype(F32), mask,
           sh_s1.reshape(1, -1).astype(F32), sh_s2.reshape(1, h).astype(F32), gate_w, sh_w1, sh_w2, tw, ts,
           nw2.reshape(1, h).astype(F32), wq, sq.reshape(1, nq).astype(F32))
    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    vmem = min(max(ka.parts.vmem_used + (16 << 20), 32 << 20), 63 << 20)
    return pl.pallas_call(
        functools.partial(_parent, ka=ka, qkvn=True), **extra,
        out_shape=(jax.ShapeDtypeStruct((t, nq), BF16), jax.ShapeDtypeStruct((t, h), BF16)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1 + (tab is not None), grid=(1,), in_specs=[anyspec] * len(ops),
            out_specs=(anyspec, anyspec)),
        compiler_params=pltpu.CompilerParams(collective_id=ka.parts.collective_id, vmem_limit_bytes=vmem),
        name=f"mkb_ka_moe-t{t}-h{h}-e{e}",
    )(jnp.reshape(layer, (1,)).astype(I32), *(() if tab is None else (jnp.asarray(tab, I32),)), *ops)
