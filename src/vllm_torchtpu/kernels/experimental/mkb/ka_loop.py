# SPDX-License-Identifier: Apache-2.0
"""MKB step 1: L Kernel A layers in one gridless call over stacked [L, ...] operands (fori_loop, dynamic layer
index), each layer the unmodified Kernel A body run through stage.run. The residual stays in VMEM between layers.
Test arm for the stage machinery: the per-layer o_proj partials come in stacked (no attention yet)."""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.mega_moe import kernel as mk
from vllm_torchtpu.kernels.experimental.mkb import stage

F32, BF16 = jnp.float32, jnp.bfloat16


def _parent(*refs, parts, nl, mp, h):
    (xa, res0, nw, bias, mask, s1, s2, gw, w1, w2, tw, ts, out, resout, res_v, res_n) = refs
    hbm_kind = [s is not None and getattr(s, "memory_space", None) in (pltpu.HBM, pl.ANY) for s in parts.in_specs]
    cp = pltpu.make_async_copy  # noqa: F841

    def stage_in(ref, i):
        return ref if hbm_kind[i] else stage.ToVmem(ref)

    # residual in
    def load_res(sem):
        c = pltpu.make_async_copy(res0, res_v, sem.at[0]); c.start(); c.wait()
    pl.run_scoped(load_res, pltpu.SemaphoreType.DMA((1,)))

    def layer(l, carry):
        ops = [xa.at[l], res_v, nw.at[l], bias.at[l], mask, s1.at[l], s2.at[l], gw.at[l], w1.at[l], w2.at[l],
               tw.at[l], ts.at[l]]
        ops = [o if (i == 1) else stage_in(o, i) for i, o in enumerate(ops)]
        stage.run(parts.kern, ops, [stage.ToVmem(out.at[l]), res_n], parts.scratch, lead=(None, None))
        res_v[...] = res_n[...]
        return carry

    lax.fori_loop(0, nl, layer, 0)

    def store_res(sem):
        c = pltpu.make_async_copy(res_v, resout, sem.at[0]); c.start(); c.wait()
    pl.run_scoped(store_res, pltpu.SemaphoreType.DMA((1,)))


def ka_loop(xa, residual, norm_w, gate_w, bias, sh_w1, sh_s1, sh_w2, sh_s2, tw, ts, *, n, rank_axis, topk=4,
            routed_scale=2.0, eps=1e-6, slots=3, router_prec="bf16", act="swigluoai", interpret=False,
            gate_pre=True):
    """Per rank under shard_map. xa [L, T, H] bf16 (stacked o_proj partials), residual [T, H]; the weights stacked
    [L, ...] as mega_moe takes them per layer. Returns (out [L, T, H], residual after layer L-1)."""
    nl, t, h = xa.shape
    e = gate_w.shape[1]
    mp = mk.padded_rows(t)
    _, _, rows, f2 = tw.shape
    pad = ((0, 0), (0, mp - t), (0, 0))
    xa_p = jnp.pad(xa, pad) if mp != t else xa
    res = jnp.pad(residual, pad[1:]) if mp != t else residual
    mask = (jnp.arange(mp) < t).astype(F32).reshape(mp, 1)
    parts = mk._build(n, mp, h, e, topk, int(sh_w1.shape[2]), rows, int(ts.shape[2]), f2, slots, float(eps),
                      float(routed_scale), True, router_prec, False, False, None, act, jnp.dtype(gate_w.dtype),
                      jnp.dtype(tw.dtype), jnp.dtype(sh_w1.dtype), bool(interpret), None, None, 1, True, 0,
                      bool(gate_pre and router_prec != "f32"), None, 1, rank_axis, frozenset(), False, "entry",
                      0, 1e-6, parts=True)
    ops = (xa_p, res, norm_w.reshape(nl, 1, h).astype(F32), bias.reshape(nl, 1, e).astype(F32), mask,
           sh_s1.reshape(nl, 1, -1).astype(F32), sh_s2.reshape(nl, 1, h).astype(F32), gate_w, sh_w1, sh_w2, tw, ts)
    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    out, resout = pl.pallas_call(
        functools.partial(_parent, parts=parts, nl=nl, mp=mp, h=h), **extra,
        out_shape=(jax.ShapeDtypeStruct((nl, mp, h), BF16), jax.ShapeDtypeStruct((mp, h), BF16)),
        in_specs=[anyspec] * len(ops),
        out_specs=(anyspec, anyspec),
        scratch_shapes=[pltpu.VMEM((mp, h), BF16), pltpu.VMEM((mp, h), BF16)],
        compiler_params=pltpu.CompilerParams(
            collective_id=parts.collective_id,
            vmem_limit_bytes=min(max(parts.vmem_used + (16 << 20), 32 << 20), 60 << 20)),
        name=f"mkb_ka_loop-l{nl}-m{mp}-h{h}-e{e}",
    )(*ops)
    return out[:, :t], resout[:t]
