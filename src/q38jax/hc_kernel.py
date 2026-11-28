"""Fused hyper-connection combine + mix (Pallas): one pass over the [Tl, 4*2560] residual."""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from q38jax import config as C
from q38jax.config import BF16, F32


_CW = 512  # mix lane chunk: keeps the f32 gate / accumulators small
_NT = (((1,), (1,)), ((), ()))  # x @ w.T: wd / wi arrive transposed (see combine_mix)


def _kernel(*refs, combine: bool, emit_x: bool, inject: bool):
    it = iter(refs)
    x_ref = next(it)
    out_ref, injp_ref = (next(it), next(it)) if combine else (None, None)
    norm_ref, wdt_ref, wu_ref = next(it), next(it), next(it)
    wit_ref = next(it) if inject else None
    xo_ref = next(it) if emit_x else None
    bin_ref = next(it)
    inj_ref = next(it) if inject else None
    xn_ref = next(it)  # VMEM scratch [tm, HS] bf16

    if combine:
        alpha = 1.0 + jnp.tanh(injp_ref[...].astype(F32) / (2 * C.S))  # 2 sigmoid(inj / S)
        o = out_ref[...].astype(F32)
    for s in range(C.S):
        sl = pl.ds(s * C.H, C.H)
        xs = x_ref[:, sl].astype(F32)
        if combine:
            xb = (xs + o * alpha[:, s:s + 1]).astype(BF16)
            if emit_x:
                xo_ref[:, sl] = xb
            xs = xb.astype(F32)
        r = jax.lax.rsqrt(jnp.mean(xs * xs, -1, keepdims=True) + C.EPS)
        xn_ref[:, sl] = (xs * r * (1.0 + norm_ref[:, sl].astype(F32))).astype(BF16)
    xn = xn_ref[...]
    dot = lambda a, b: jax.lax.dot_general(a, b, _NT, preferred_element_type=F32)
    d = dot(xn, wdt_ref[...]).astype(BF16).astype(F32)
    # u / 2 is exact in bf16, so z = bf16(u/2 @ wu) = bf16(u @ wu) / 2 and sigmoid = (1 + tanh z) / 2.
    uh = (0.5 * jax.nn.silu(d / C.S)).astype(BF16)
    for c in range(C.H // _CW):
        acc = None
        for s in range(C.S):
            sl = pl.ds(s * C.H + c * _CW, _CW)
            z = jnp.dot(uh, wu_ref[:, sl], preferred_element_type=F32).astype(BF16).astype(F32)
            xs = xn_ref[:, sl].astype(F32)
            term = (1.0 + jnp.tanh(z)) * xs
            acc = term if acc is None else acc + term
        bin_ref[:, pl.ds(c * _CW, _CW)] = (acc * (0.5 / C.S)).astype(BF16)
    if inject:
        inj_ref[...] = dot(xn, wit_ref[...]).astype(BF16)


@functools.partial(jax.jit, static_argnames=("idx", "emit_x", "tm", "interpret"))
def combine_mix(x: jax.Array, out: jax.Array | None, inj_prev: jax.Array | None, p: dict,
                idx: tuple[int, ...] = (), emit_x: bool = True, tm: int = 128,
                interpret: bool = False) -> tuple[jax.Array | None, jax.Array, jax.Array | None]:
    """x [Tl, HS]; out [Tl, H] / inj_prev [Tl, S] or None (no combine); p: norm, wd, wu, wi?
    stacked over leading dims that idx selects (BlockSpec index, so no per-layer weight copy).

    Returns (x_new or x, or None without emit_x; block_in [Tl, H]; inj [Tl, S] or None).
    """
    t = x.shape[0]
    combine, inject = out is not None, "wi" in p
    emit = combine and emit_x
    tm = min(tm, t)
    lead = (None,) * len(idx)
    row = lambda w: pl.BlockSpec((tm, w), lambda i: (i, 0))
    wspec = lambda a: pl.BlockSpec(lead + a.shape[-2:], lambda i: idx + (0, 0),
                                   pipeline_mode=pl.Buffered(1))
    norm = p["norm"].reshape(p["norm"].shape[:-1] + (1, C.HS))
    # TPU stores [.., 10240, 320] / [.., 10240, 4] with 10240 minor: the transposes are bitcasts,
    # while row-major operands cost a full relayout of the stacked weights every call.
    ws = [norm, jnp.swapaxes(p["wd"], -1, -2), p["wu"]]
    if inject:
        ws.append(jnp.swapaxes(p["wi"], -1, -2))
    ins = [x] + ([out, inj_prev] if combine else []) + ws
    in_specs = ([row(C.HS)] + ([row(C.H), row(C.S)] if combine else [])
                + [wspec(a) for a in ws])
    shapes = ([(C.HS, x.dtype)] if emit else []) + [(C.H, BF16)] + ([(C.S, BF16)] if inject else [])
    res = list(pl.pallas_call(
        functools.partial(_kernel, combine=combine, emit_x=emit, inject=inject),
        grid=(t // tm,),
        in_specs=in_specs,
        out_specs=[row(w) for w, _ in shapes],
        out_shape=[jax.ShapeDtypeStruct((t, w), dt) for w, dt in shapes],
        scratch_shapes=[pltpu.VMEM((tm, C.HS), BF16)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",),
                                             vmem_limit_bytes=56 * 1024 * 1024),
        interpret=interpret,
    )(*ins))
    xo = res.pop(0) if emit else (x if emit_x else None)
    bi = res.pop(0)
    return xo, bi, (res.pop(0) if inject else None)
