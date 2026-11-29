"""x @ w[li] on layer-stacked weights w [L, K, N] with li traced (the layer loop).

An XLA dot on a dynamically indexed stacked weight makes XLA give the loop-carried stack its own
tiling, i.e. relayout the whole stack once per step; the BlockSpec reads layer li in place.
"""
from __future__ import annotations

import itertools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from q38jax.config import F32
from q38jax.env import env_bool

_VMEM_LIMIT = 48 * 1024 * 1024


def _kernel(li_ref, x_ref, w_ref, o_ref):
    del li_ref  # read by the weight BlockSpec
    o_ref[...] = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=F32).astype(o_ref.dtype)


def stacked_mm(x: jax.Array, w: jax.Array, li: jax.Array, out_dtype=F32, tn: int = 512
               ) -> jax.Array:
    """dot(x [T, K], w[li] [K, N], f32 accumulation) as out_dtype [T, N]."""
    t, k = x.shape
    n = w.shape[-1]
    tn = math.gcd(n, tn) if n % 128 == 0 else n  # small N (e.g. GDN b / a): one full-width block
    if w.shape[1] != k:
        raise ValueError(f"stacked_mm: x {x.shape}, w {w.shape}, tn {tn}")
    return pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, grid=(n // tn,),
            in_specs=[pl.BlockSpec((t, k), lambda j, l: (0, 0), pipeline_mode=pl.Buffered(1)),
                      pl.BlockSpec((None, k, tn), lambda j, l: (l[0], 0, j))],
            out_specs=pl.BlockSpec((t, tn), lambda j, l: (0, j))),
        out_shape=jax.ShapeDtypeStruct((t, n), out_dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",),
                                             vmem_limit_bytes=_VMEM_LIMIT),
        name="stacked_mm",
        interpret=env_bool("Q38JAX_PALLAS_INTERPRET", False),
    )(jnp.asarray(li, jnp.int32).reshape(1), x, w)


def _many_kernel(li_ref, x_ref, *refs):
    del li_ref
    n = len(refs) // 2
    for w_ref, o_ref in zip(refs[:n], refs[n:]):
        o_ref[...] = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=F32).astype(o_ref.dtype)


def stacked_mm_many(x: jax.Array, ws: tuple[jax.Array, ...], li: jax.Array, out_dtype=F32
                    ) -> tuple[jax.Array, ...]:
    """stacked_mm for several small weights [L, K, N_i] in one kernel (one read of x)."""
    t, k = x.shape
    if any(w.shape[1] != k for w in ws):
        raise ValueError(f"stacked_mm_many: x {x.shape}, w {[w.shape for w in ws]}")
    return tuple(pl.pallas_call(
        _many_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, grid=(1,),
            in_specs=[pl.BlockSpec((t, k), lambda j, m: (0, 0))]
            + [pl.BlockSpec((None, k, w.shape[-1]), lambda j, m: (m[0], 0, 0)) for w in ws],
            out_specs=[pl.BlockSpec((t, w.shape[-1]), lambda j, m: (0, 0)) for w in ws]),
        out_shape=[jax.ShapeDtypeStruct((t, w.shape[-1]), out_dtype) for w in ws],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_VMEM_LIMIT),
        name="stacked_mm_many",
        interpret=env_bool("Q38JAX_PALLAS_INTERPRET", False),
    )(jnp.asarray(li, jnp.int32).reshape(1), x, *ws))


def wmm_many(x: jax.Array, ws: tuple[jax.Array, ...], li: int | jax.Array, out_dtype=F32
             ) -> tuple[jax.Array, ...]:
    """x @ w[li] for several small weights: one XLA dot on the concatenated w[li] for a static
    li, else stacked_mm_many (a traced li would concatenate per call)."""
    if isinstance(li, int):
        y = jnp.dot(x, jnp.concatenate([w[li] for w in ws], -1),
                    preferred_element_type=F32).astype(out_dtype)
        return tuple(jnp.split(y, list(itertools.accumulate(w.shape[-1] for w in ws[:-1])), -1))
    return stacked_mm_many(x, ws, li, out_dtype)


_NT = (((1,), (1,)), ((), ()))


def _mv_kernel(li_ref, x_ref, w_ref, o_ref):
    del li_ref
    w8 = jnp.broadcast_to(w_ref[...], (8, w_ref.shape[-1]))  # MXU LHS takes >= 8 rows
    o_ref[...] = jax.lax.dot_general(w8, x_ref[...], _NT, preferred_element_type=F32)[:1]


def stacked_mv(x: jax.Array, w: jax.Array, li: jax.Array) -> jax.Array:
    """x [T, K] @ w[li] as f32 [T]; w [L, 1, K] (lane-dense), or [L, K, 1], reshaped here (a
    relayout: inside a loop, pass it pre-shaped)."""
    t, k = x.shape
    if w.shape[1:] not in ((k, 1), (1, k)):
        raise ValueError(f"stacked_mv: x {x.shape}, w {w.shape}")
    return pl.pallas_call(
        _mv_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, grid=(1,),
            in_specs=[pl.BlockSpec((t, k), lambda j, m: (0, 0)),
                      pl.BlockSpec((None, 1, k), lambda j, m: (m[0], 0, 0))],
            out_specs=pl.BlockSpec((1, t), lambda j, m: (0, 0))),
        out_shape=jax.ShapeDtypeStruct((1, t), F32),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_VMEM_LIMIT),
        name="stacked_mv",
        interpret=env_bool("Q38JAX_PALLAS_INTERPRET", False),
    )(jnp.asarray(li, jnp.int32).reshape(1), x, w.reshape(w.shape[0], 1, k))[0]


def wmv(x: jax.Array, w: jax.Array, li: int | jax.Array) -> jax.Array:
    """x @ w[li] (w as stacked_mv takes it) as f32 [T]: XLA for a static li, else stacked_mv."""
    if isinstance(li, int):
        return jnp.dot(x, w[li].reshape(-1, 1), preferred_element_type=F32)[:, 0]
    return stacked_mv(x, w, li)


def wmm(x: jax.Array, w: jax.Array, li: int | jax.Array, out_dtype=F32) -> jax.Array:
    """x @ w[li] (f32 accumulation) as out_dtype: XLA for a static li, else stacked_mm."""
    if isinstance(li, int):
        return jnp.dot(x, w[li], preferred_element_type=F32).astype(out_dtype)
    return stacked_mm(x, w, li, out_dtype)

