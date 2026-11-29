"""x @ w[li] on layer-stacked weights w [L, K, N] with li traced (the layer loop).

An XLA dot on a dynamically indexed stacked weight makes XLA give the loop-carried stack its own
tiling, i.e. relayout the whole stack once per step; the BlockSpec reads layer li in place.
"""
from __future__ import annotations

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
    tn = math.gcd(n, tn)
    if w.shape[1] != k or tn % 128:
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


def wmm(x: jax.Array, w: jax.Array, li: int | jax.Array, out_dtype=F32) -> jax.Array:
    """x @ w[li] (f32 accumulation) as out_dtype: XLA for a static li, stacked_mm for a traced one."""
    if isinstance(li, int):
        return jnp.dot(x, w[li], preferred_element_type=F32).astype(out_dtype)
    return stacked_mm(x, w, li, out_dtype)

