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


def dot_kc(x, w, *, tn, kc, trans=False):
    """N tiles of tn, K in chunks of kc accumulated in f32 in order (XLA's K-window iteration)."""
    t, k = x.shape
    n = w.shape[0] if trans else w.shape[1]
    def body(x_ref, w_ref, o_ref):
        acc = None
        for c in range(k // kc):
            xs = x_ref[:, c * kc:(c + 1) * kc]
            if trans:
                y = lax.dot_general(xs, w_ref[:, c * kc:(c + 1) * kc], (((1,), (1,)), ((), ())), preferred_element_type=F32)
            else:
                y = jnp.dot(xs, w_ref[c * kc:(c + 1) * kc, :], preferred_element_type=F32)
            acc = y if acc is None else acc + y
        o_ref[...] = acc.astype(o_ref.dtype)
    wspec = pl.BlockSpec((tn, k), lambda j: (j, 0)) if trans else pl.BlockSpec((k, tn), lambda j: (0, j))
    return pl.pallas_call(body, out_shape=jax.ShapeDtypeStruct((t, n), x.dtype), grid=(pl.cdiv(n, tn),),
                          in_specs=[pl.BlockSpec((t, k), lambda j: (0, 0)), wspec],
                          out_specs=pl.BlockSpec((t, tn), lambda j: (0, j)),
                          compiler_params=pltpu.CompilerParams(vmem_limit_bytes=100 << 20), name=f"ds_dot_kc{kc}")(x, w)


def add_norm_xp(xa, res, w):
    """residual rounded to bf16 for the output, the norm on the unrounded f32 sum (XLA convert-pair elision)."""
    def body(a_ref, r_ref, w_ref, o_ref):
        rf = a_ref[...].astype(F32) + r_ref[...].astype(F32)
        o_ref[...] = (rf * lax.rsqrt(jnp.mean(rf * rf, axis=-1, keepdims=True) + P.EPS) * w_ref[...]).astype(o_ref.dtype)
    vm = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(body, out_shape=jax.ShapeDtypeStruct(xa.shape, xa.dtype), in_specs=[vm] * 3, out_specs=vm,
                          name="ds_add_norm_xp")(xa, res, w.reshape(1, -1).astype(F32))


def act_var(y, mode):
    lim, al, be = P.SWIGLU
    def body(y_ref, o_ref):
        v = y_ref[...].astype(F32)
        d = v.shape[-1] // 2
        g = jnp.minimum(v[:, :d], lim)
        u = jnp.clip(v[:, d:], -lim, lim)
        z = al * g
        if mode == "f32":
            sg = jax.nn.sigmoid(z)
        elif mode == "f32_recip":
            sg = 1.0 / (1.0 + jnp.exp(-z))
        elif mode == "f32_tanh":
            sg = 0.5 * jnp.tanh(0.5 * z) + 0.5
        else:  # f32_lax
            sg = lax.logistic(z)
        o_ref[...] = (g * sg * (u + be)).astype(o_ref.dtype)
    vm = pl.BlockSpec(memory_space=pltpu.VMEM)
    t, n2 = y.shape
    return pl.pallas_call(body, out_shape=jax.ShapeDtypeStruct((t, n2 // 2), y.dtype), in_specs=[vm], out_specs=vm,
                          name=f"ds_act_{mode}")(y)


def main2():
    for t in [int(v) for v in os.environ.get("TS", "8,16,24,32").split(",")]:
        rows = t // 8 * 7
        for nm, (k, n) in dict(qkv=(6144, 1280), gu=(6144, 3072)).items():
            x, w = rnd((t, k), 1), rnd((k, n), 2, k ** -0.5)
            ref = jax.jit(P.mm)(x, w)
            for tn in (256, 512):
                for kc in (3072, 2048, 1536, 1024, 512):
                    if n % tn == 0:
                        rep("dot_" + nm, t, f"tn{tn}_kc{kc}", dot_kc(x, w, tn=tn, kc=kc), ref)
        x, w = rnd((rows, 6144), 3), rnd((25008, 6144), 4, 6144 ** -0.5)
        ref = jax.jit(lambda a, b: jnp.dot(a, b.T, preferred_element_type=F32).astype(BF16))(x, w)
        for kc in (3072, 2048, 1536, 1024, 512):
            rep("lmh", t, f"tn1024_kc{kc}", dot_kc(x, w, tn=1024, kc=kc, trans=True), ref)
        x, res = rnd((t, 6144), 5), rnd((t, 6144), 6)
        w = 1.0 + rnd((6144,), 7, 0.05, F32)
        ra, _ = jax.jit(P.add_norm)(x, res, w)
        rep("add_norm", t, "xp", add_norm_xp(x, res, w), ra)
        y = rnd((t, 3072), 10, 3.0)
        ref = jax.jit(P.act)(y)
        for m in ("f32", "f32_recip", "f32_tanh", "f32_lax"):
            rep("act", t, m, act_var(y, m), ref)
    print("OPCHECK_DONE", flush=True)


if __name__ == "__main__":
    main2() if os.environ.get("OPCHECK", "1") == "2" else main()
