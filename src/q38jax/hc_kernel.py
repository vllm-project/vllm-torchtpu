"""Fused hyper-connection combine + mix (Pallas): one pass over the [Tl, 4*2560] residual."""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from q38jax import config as C
from q38jax.config import BF16, F32


def _kernel(x_ref, out_ref, injp_ref, norm_ref, wd_ref, wu_ref, wi_ref,
            xo_ref, bin_ref, inj_ref, *, combine: bool, inject: bool):
    x = x_ref[...].astype(F32)  # [tm, HS]
    tm = x.shape[0]
    if combine:
        alpha = 2.0 * jax.nn.sigmoid(injp_ref[...].astype(F32) / C.S)  # [tm, S]
        o = out_ref[...].astype(F32)
        x = jnp.concatenate([x[:, s * C.H:(s + 1) * C.H] + o * alpha[:, s:s + 1]
                             for s in range(C.S)], 1).astype(BF16).astype(F32)
        xo_ref[...] = x.astype(BF16)
    w1 = 1.0 + norm_ref[...].astype(F32)  # [1, HS]
    parts = []
    for s in range(C.S):
        xs = x[:, s * C.H:(s + 1) * C.H]
        r = jax.lax.rsqrt(jnp.mean(xs * xs, -1, keepdims=True) + C.EPS)
        parts.append((xs * r * w1[:, s * C.H:(s + 1) * C.H]).astype(BF16))
    xn = jnp.concatenate(parts, 1)  # [tm, HS] bf16
    d = jnp.dot(xn, wd_ref[...], preferred_element_type=F32).astype(BF16).astype(F32)
    u = jax.nn.silu(d / C.S).astype(BF16)
    g = jax.nn.sigmoid(jnp.dot(u, wu_ref[...], preferred_element_type=F32).astype(BF16).astype(F32))
    acc = jnp.zeros((tm, C.H), F32)
    for s in range(C.S):
        acc = acc + g[:, s * C.H:(s + 1) * C.H] * parts[s].astype(F32)
    bin_ref[...] = (acc / C.S).astype(BF16)
    if inject:
        inj_ref[...] = jnp.dot(xn, wi_ref[...], preferred_element_type=F32).astype(BF16)


@functools.partial(jax.jit, static_argnames=("tm", "interpret"))
def combine_mix(x, out, inj_prev, p: dict, tm: int = 128, interpret: bool = False):
    """x [Tl, HS]; out [Tl, H] / inj_prev [Tl, S] or None (no combine); p: norm, wd, wu, wi?.

    Returns (x_new or x, block_in [Tl, H], inj [Tl, S] or None).
    """
    t = x.shape[0]
    combine, inject = out is not None, "wi" in p
    tm = min(tm, t)
    if not combine:
        out = jnp.zeros((t, C.H), BF16)
        inj_prev = jnp.zeros((t, C.S), BF16)
    wi = p["wi"] if inject else jnp.zeros((C.HS, C.S), BF16)
    row = lambda w: pl.BlockSpec((tm, w), lambda i: (i, 0))
    full = lambda a: pl.BlockSpec(a.shape, lambda i: (0,) * a.ndim)
    norm = p["norm"].reshape(1, C.HS)
    xo, bi, inj = pl.pallas_call(
        functools.partial(_kernel, combine=combine, inject=inject),
        grid=(t // tm,),
        in_specs=[row(C.HS), row(C.H), row(C.S), full(norm), full(p["wd"]), full(p["wu"]),
                  full(wi)],
        out_specs=[row(C.HS), row(C.H), row(C.S)],
        out_shape=[jax.ShapeDtypeStruct((t, C.HS), BF16), jax.ShapeDtypeStruct((t, C.H), BF16),
                   jax.ShapeDtypeStruct((t, C.S), BF16)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",),
                                             vmem_limit_bytes=100 * 1024 * 1024),
        interpret=interpret,
    )(x, out, inj_prev, norm, p["wd"], p["wu"], wi)
    return (xo if combine else x), bi, (inj if inject else None)
