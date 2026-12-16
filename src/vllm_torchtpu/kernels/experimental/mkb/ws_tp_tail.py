# SPDX-License-Identifier: Apache-2.0
"""The whole-step program's MoE block on the TP-only layout: Kernel A's body (AR1 -> add + Gemma RMSNorm -> router ->
shared expert -> [routed] -> AR2 (+ qkvn)) with step 5 = the TP-only expert stream (ws_moe_tp: moe_tp_stream v5 as
route / prime / run / combine over [L, E, ...] stacks, l traced) instead of the EP routed experts.

Kernel A hands the routes token-major as [T * topk, 1] columns (logical expert ids, bf16-exact weights); the hook
copies them into the v5 layouts (idc [R, 1], idr [1, R], wr [1, R]), runs the stream on the normalized rows and adds
the rank's routed partial to the shared-expert partial in one bf16 add (vLLM moe_runner: shared + routed), as the
EP hook does. AR2 then sums the per-rank partials.

  tp_stage(...)              -> TpMoe (Kernel A parts with routed on + the v5 config)
  tp_hook(tm, refs, l)       -> the routed= callable for layer l (refs: ws_moe_tp.MoeRefs of HBM stacks)
  tp_moe(...)                one layer as its own call (the per-layer reference of the period program)
"""

import dataclasses
import functools
import os

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk
from vllm_torchtpu.kernels.experimental.mkb import stage, ws_moe_tp as wm
from vllm_torchtpu.kernels.experimental.mkb.ep_layer import _routed_placeholder

F32, BF16, I32 = jnp.float32, jnp.bfloat16, jnp.int32
# v5 weight-ring depth per T (a DMA pipeline depth: same bits). T96: the stream is compute-bound there (da) and one ring
# slot (3.75 MiB) is what the program's scoped region lacks; MKB_WS_V5_AHEAD="96:2,128:2" overrides.
AHEAD = {128: 2}  # T96 back to 3 with qkvn_late (wq out of the Kernel A scope)
AHEAD.update({int(a): int(b) for a, b in (kv.split(":") for kv in os.environ.get("MKB_WS_V5_AHEAD", "").split(",") if kv)})


@dataclasses.dataclass(frozen=True)
class TpMoe:
    ka_parts: object
    cfg: object        # ws_moe_tp.MoeCfg
    rank_axis: str
    hier: object = None

    @property
    def vmem_scoped(self):
        """Kernel A's scope + the stream's (nested inside step 5) + the hook's route columns / partial."""
        c = self.cfg
        r = c.t * c.topk
        return int(self.ka_parts.vmem_used + wm.moe_bytes(c)["total"] + 3 * r * 4 * 8 + c.t * c.k * 2)


def tp_stage(*, n, t, h, e, is2, f, rank_axis, topk=4, routed_scale=2.0, eps=1e-6, act="swigluoai", nq=0,
             qkvn_eps=1e-6, gate_dtype=F32, sw_dtype=jnp.float8_e4m3fn, hier=None, interpret=False,
             router_prec="bf16", ahead=None):
    """Kernel A parts (routed on) + the v5 stream config. f: the per-rank expert intermediate slice (F / n)."""
    mp = mk.padded_rows(t)
    assert mp == t, "TP MoE stage: T a multiple of the row alignment"
    if mk.rh_form(hier) is not None:
        hier = mk.rh_normalize(hier, mp, h, n)
    fs = h // 2
    parts = mk._build(n, mp, h, e, topk, int(is2), h + fs, 8, 2 * fs, 2, float(eps), float(routed_scale), True,
                      router_prec, False, False, None, act, jnp.dtype(gate_dtype), jnp.dtype(jnp.float4_e2m1fn),
                      jnp.dtype(sw_dtype), bool(interpret), os.environ.get("MKB_KA_PROBE") or None, hier, 1, True, 0,
                      False, None, 1, rank_axis, frozenset(), False, "entry", int(nq), float(qkvn_eps), parts=True,
                      qkvn_late=bool(nq) and os.environ.get("MKB_QKVN_LATE", "1") == "1",
                      routed=_routed_placeholder)
    ahead = AHEAD.get(t, 3) if ahead is None else int(ahead)
    cfg = wm.MoeCfg(t=t, topk=topk, e=e, k=h, f=f, ahead=ahead, fuse_act=act)
    return TpMoe(ka_parts=parts, cfg=cfg, rank_axis=rank_axis, hier=hier)


def tp_hook(tm: TpMoe, refs, l, x_buf=None):
    """The routed= callable of Kernel A's step 5 for layer l (traced ok): refs = ws_moe_tp.MoeRefs of the HBM stacks.
    x_buf: a parent VMEM buffer dead during the stream, bf16 [x_rows, K], lent to v5 as x_all (borrow_x)."""
    c = tm.cfg
    t, r = c.t, c.t * c.topk

    def hook(ids_col, w_col, xn_v, part, shared=None):
        if shared is not None:
            shared()

        def region(idc_v, idr_v, wr_v, out_v, *scr):
            idc_v[...] = ids_col[:r]
            idr_v[...] = ids_col[:r].reshape(1, r)
            wr_v[...] = w_col[:r].reshape(1, r)
            s = wm.MoeScr(c, scr, x_buf=x_buf)
            num = wm.route(refs, s, l, xn_v.at[pl.ds(0, t)], idc_v, idr_v, wr_v)
            wm.prime(refs, s, l, num)
            wm.run(refs, s, l, num)
            wm.combine(refs, s, l, out_v, idc_v, wr_v)
            part[pl.ds(0, t), :] = (part[pl.ds(0, t), :].astype(F32) + out_v[...].astype(F32)).astype(BF16)
        pl.run_scoped(region, pltpu.VMEM((r, 1), I32), pltpu.VMEM((1, r), I32), pltpu.VMEM((1, r), F32),
                      pltpu.VMEM((t, c.k), BF16), *wm.moe_scratch(c, borrow_x=x_buf is not None))
    hook.takes_shared = False
    return hook


def _parent(l0_s, *refs, tm, qkvn):
    tab_s = None
    if tm.hier:
        tab_s, *refs = refs
    (xa, res0, nw, bias, mask, s1, s2, gw, w1s, w2s, tw1, ts1, tw2, ts2), refs = refs[:14], refs[14:]
    nxt, (out, resout) = (refs[:3], refs[3:]) if qkvn else ((), refs)
    parts = tm.ka_parts
    hbm_kind = [s is not None and getattr(s, "memory_space", None) in (pltpu.HBM, pl.ANY) for s in parts.in_specs]
    hook = tp_hook(tm, wm.MoeRefs(tw1, ts1, tw2, ts2), l0_s[0])
    kern = functools.partial(parts.kern, routed=hook)
    ops = [xa, res0, nw, bias, mask, s1, s2, gw, w1s, w2s, None, None, *nxt]
    ops = [o if (o is None or hbm_kind[i]) else stage.ToVmem(o) for i, o in enumerate(ops)]
    stage.run(kern, ops, [stage.ToVmem(out), stage.ToVmem(resout)], parts.scratch, lead=(None, tab_s))


def tp_moe(xa, residual, norm_w, gate_w, bias, sh_w1, sh_s1, sh_w2, sh_s2, w1, s1, w2, s2, layer, *, n, rank_axis,
           topk=4, routed_scale=2.0, eps=1e-6, act="swigluoai", qkv_next=None, valid=None, ar=None, ar_tab=None,
           interpret=False, qkvn_eps=1e-6):
    """One layer per rank under shard_map over the 1-D TP mesh: as ep_layer.ep_moe with the TP-only stacks
    w1 [L, E, 2F, H] fp4 (wide), s1 [L, E, 2F/128, 1, H] f32, w2 [L, E, F, H] fp4, s2 [L, E, F/128, 1, H] f32 (F the
    rank's slice) at row `layer`. ar / ar_tab: Kernel A's AR form ("flat" | "hier_full" | "hier_ag" | "rh_*")."""
    form, tab = None, None
    if ar not in (None, "flat"):
        assert ar_tab is not None, f"tp_moe: ar={ar!r} needs ar_tab"
        form, tab = (ar[5:] if ar.startswith("hier_") else ar), ar_tab
    t, h = xa.shape
    e = gate_w.shape[0]
    tm = tp_stage(n=n, t=t, h=h, e=e, is2=sh_w1.shape[1], f=w2.shape[2], rank_axis=rank_axis, topk=topk,
                  routed_scale=routed_scale, eps=eps, act=act, nq=0 if qkv_next is None else qkv_next[1].shape[1],
                  qkvn_eps=qkvn_eps, gate_dtype=gate_w.dtype, sw_dtype=sh_w1.dtype, hier=form, interpret=interpret)
    mask = jnp.ones((t, 1), F32) if valid is None else (jnp.arange(t)[:, None] < valid).astype(F32)
    ops = (xa, residual, norm_w.reshape(1, h).astype(F32), bias.reshape(1, e).astype(F32), mask,
           sh_s1.reshape(1, -1).astype(F32), sh_s2.reshape(1, h).astype(F32), gate_w, sh_w1, sh_w2, w1, s1, w2, s2)
    nq = h
    if qkv_next is not None:
        nw2, wq, sq = qkv_next
        nq = wq.shape[1]
        ops += (nw2.reshape(1, h).astype(F32), wq, sq.reshape(1, nq).astype(F32))
    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    return pl.pallas_call(
        functools.partial(_parent, tm=tm, qkvn=qkv_next is not None), **extra,
        out_shape=(jax.ShapeDtypeStruct((t, nq), BF16), jax.ShapeDtypeStruct((t, h), BF16)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1 + (tab is not None), grid=(1,), in_specs=[anyspec] * len(ops),
            out_specs=(anyspec, anyspec)),
        compiler_params=pltpu.CompilerParams(collective_id=tm.ka_parts.collective_id,
                                             vmem_limit_bytes=min(tm.vmem_scoped + (8 << 20), 63 << 20)),
        name=f"mkb_tp_moe-t{t}-h{h}-e{e}",
    )(jnp.reshape(layer, (1,)).astype(I32), *(() if tab is None else (jnp.asarray(tab, I32),)), *ops)
