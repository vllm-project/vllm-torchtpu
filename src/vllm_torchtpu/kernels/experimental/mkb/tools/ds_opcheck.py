# SPDX-License-Identifier: Apache-2.0
"""F1 per-op bit check on one TPU core: each draft op as a standalone XLA jit (the post_c16 JAX copy) vs Pallas
variants (draft_stage), same random inputs; prints OPCHECK {op, t, variant, ndiff, size, maxabs}."""
import functools
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.mkb import draft_stage as DS
from vllm_torchtpu.kernels.experimental.mkb.tools import post_c16 as P

F32, BF16 = jnp.float32, jnp.bfloat16


def rnd(shape, seed, scale=1.0, dtype=BF16):
    return (jax.random.normal(jax.random.PRNGKey(seed), shape, F32) * scale).astype(dtype)


def rep(op, t, var, got, ref):
    g, r = np.asarray(got.astype(F32)), np.asarray(ref.astype(F32))
    nd = int(np.sum(g != r))
    print("OPCHECK " + json.dumps(dict(op=op, t=t, var=var, ndiff=nd, size=int(g.size),
                                       maxabs=float(np.max(np.abs(g - r))) if nd else 0.0)), flush=True)


def norm_var(x, w, mode):
    def body(x_ref, w_ref, o_ref):
        xf = x_ref[...].astype(F32)
        n = xf.shape[-1]
        if mode == "mean":
            ms = jnp.mean(xf * xf, axis=-1, keepdims=True)
        elif mode == "mulinv":
            ms = jnp.sum(xf * xf, axis=-1, keepdims=True) * (1.0 / n)
        elif mode == "div":
            ms = jnp.sum(xf * xf, axis=-1, keepdims=True) / n
        else:  # lane-tree: sum 128-lane chunks first, then lanes
            sq = xf * xf
            acc = sq[:, :128]
            for c in range(1, n // 128):
                acc = acc + sq[:, c * 128:(c + 1) * 128]
            ms = jnp.sum(acc, axis=-1, keepdims=True) * (1.0 / n)
        o_ref[...] = (xf * lax.rsqrt(ms + P.EPS) * w_ref[...]).astype(o_ref.dtype)
    vm = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(body, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype), in_specs=[vm, vm], out_specs=vm,
                          name=f"ds_norm_{mode}")(x, w.reshape(1, -1).astype(F32))


def main():
    ts = [int(v) for v in os.environ.get("TS", "8,16,24,32").split(",")]
    for t in ts:
        rows = t // 8 * 7
        shapes = dict(qkv=(6144, 1280), o=(1024, 6144), gu=(6144, 3072), d=(1536, 6144))
        for nm, (k, n) in shapes.items():
            x, w = rnd((t, k), 1), rnd((k, n), 2, k ** -0.5)
            ref = jax.jit(P.mm)(x, w)
            for tn in (128, 256, 512, 1024):
                if n % tn == 0 or tn < n:
                    rep("dot_" + nm, t, f"tn{tn}", DS.dot_wk(x, w, tn=tn), ref)
            # bf16 output from the MXU directly
            rep("dot_" + nm, t, "xla_bf16out", jax.jit(lambda a, b: jnp.dot(a, b))(x, w), ref)
        x, w = rnd((rows, 6144), 3), rnd((25008, 6144), 4, 6144 ** -0.5)
        ref = jax.jit(lambda a, b: jnp.dot(a, b.T, preferred_element_type=F32).astype(BF16))(x, w)
        for tn in (512, 1024, 2048):
            rep("lmh", t, f"tn{tn}", DS.dot_wk(x, w, tn=tn, trans=True), ref)
        x, res = rnd((t, 6144), 5), rnd((t, 6144), 6)
        w = 1.0 + rnd((6144,), 7, 0.05, F32)
        ref = jax.jit(P.gemma_norm)(x, w)
        for m in ("mean", "mulinv", "div", "lanetree"):
            rep("norm", t, m, norm_var(x, w, m), ref)
        ra, rr = jax.jit(P.add_norm)(x, res, w)
        a, r_ = DS.add_norm(x, res, w, eps=P.EPS)
        rep("add_norm", t, "pallas", a, ra)
        rep("add_norm_res", t, "pallas", r_, rr)
        for nm, hq in (("qn", 8), ("kn", 1)):
            q = rnd((t, hq, 128), 8)
            wq = 1.0 + rnd((128,), 9, 0.05, F32)
            ref = jax.jit(P.gemma_norm)(q, wq)
            rep(nm, t, "pallas", DS.gnorm(q, wq, eps=P.EPS), ref)
            for m in ("mean", "mulinv", "div"):
                rep(nm, t, m, norm_var(q.reshape(-1, 128), wq, m).reshape(q.shape), ref)
        y = rnd((t, 3072), 10, 3.0)
        ref = jax.jit(P.act)(y)
        rep("act", t, "ref_act", DS.act(y, P.SWIGLU), ref)
        rep("act", t, "act16", DS.act(y, P.SWIGLU, op16=True), ref)
        # chained (as in the draft): norm feeding the dot inside one XLA fusion context
        h = rnd((t, 6144), 11)
        wq = rnd((6144, 1280), 12, 6144 ** -0.5)
        ref = jax.jit(lambda a, ww, b: P.mm(P.gemma_norm(a, ww), b))(h, w, wq)
        rep("norm>dot_qkv", t, "pallas", DS.dot_wk(DS.gnorm(h, w, eps=P.EPS), wq, tn=256), ref)
        rep("norm>dot_qkv", t, "xla_sep", jax.jit(P.mm)(jax.jit(P.gemma_norm)(h, w), wq), ref)
        g = rnd((t, 3072), 13, 3.0)
        wd = rnd((1536, 6144), 14, 1536 ** -0.5)
        ref = jax.jit(lambda a, b: P.mm(P.act(a), b))(g, wd)
        rep("act>dot_d", t, "pallas", DS.dot_wk(DS.act(g, P.SWIGLU), wd, tn=512), ref)
        rep("act>dot_d", t, "xla_sep", jax.jit(P.mm)(jax.jit(P.act)(g), wd), ref)
    print("OPCHECK_DONE", flush=True)


if __name__ == "__main__":
    main()
