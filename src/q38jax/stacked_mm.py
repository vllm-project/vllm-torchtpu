# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""x @ w[li] on layer-stacked weights w [L, K, N] with li traced (the layer loop).

An XLA dot on a dynamically indexed stacked weight makes XLA give the loop-carried stack
its own tiling, i.e. relayout the whole stack once per step; the BlockSpec reads layer
li in place.
"""

from __future__ import annotations

import contextlib
import contextvars
import itertools
import math
from collections.abc import Iterator

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from q38jax.config import F32
from q38jax.env import env_bool

_VMEM_LIMIT = 48 * 1024 * 1024
_FIXED = contextvars.ContextVar("q38jax_fixed_layer", default=False)


@contextlib.contextmanager
def fixed_layer(on: bool) -> Iterator[None]:
    """A traced li that is a constant at the call site takes the static-li (XLA) path;
    XLA folds the index, so the program is the int li one."""
    tok = _FIXED.set(on)
    try:
        yield
    finally:
        _FIXED.reset(tok)


def _static(li: int | jax.Array) -> bool:
    return isinstance(li, int) or _FIXED.get()


def _kernel(li_ref, x_ref, w_ref, o_ref):
    del li_ref  # read by the weight BlockSpec
    o_ref[...] = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=F32).astype(
        o_ref.dtype
    )


def _hbm_kernel(li_ref, x_ref, w_ref, o_hbm, buf, sems):
    """_kernel with the output column blocks DMA'd straight to HBM (two slots in
    flight)."""
    del li_ref
    j, nj, tn = pl.program_id(0), pl.num_programs(0), buf.shape[-1]
    slot = j % 2

    def copy(jj, s):
        return pltpu.make_async_copy(
            buf.at[s], o_hbm.at[:, pl.ds(jj * tn, tn)], sems.at[s]
        )

    @pl.when(j >= 2)
    def _():
        copy(j - 2, slot).wait()

    buf[slot] = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=F32).astype(
        buf.dtype
    )
    copy(j, slot).start()

    @pl.when(j == nj - 1)
    def _():
        copy(j, slot).wait()

        @pl.when(j >= 1)
        def _():
            copy(j - 1, 1 - slot).wait()


def stacked_mm(
    x: jax.Array,
    w: jax.Array,
    li: jax.Array,
    out_dtype=F32,
    tn: int = 512,
    hbm_out: bool = False,
) -> jax.Array:
    """dot(x [T, K], w[li] [K, N], f32 accumulation) as out_dtype [T, N]. hbm_out: the
    kernel writes the result to HBM itself, so XLA cannot stage it in VMEM and copy it
    out after."""
    t, k = x.shape
    n = w.shape[-1]
    tn = (
        math.gcd(n, tn) if n % 128 == 0 else n
    )  # small N (e.g. GDN b / a): one full-width block
    if w.shape[1] != k:
        raise ValueError(f"stacked_mm: x {x.shape}, w {w.shape}, tn {tn}")
    x_spec = pl.BlockSpec(
        (t, k), lambda j, li_ref: (0, 0), pipeline_mode=pl.Buffered(1)
    )
    w_spec = pl.BlockSpec((None, k, tn), lambda j, li_ref: (li_ref[0], 0, j))
    if hbm_out:
        kern, out_spec, sem = (
            _hbm_kernel,
            pl.BlockSpec(memory_space=pltpu.HBM),
            "arbitrary",
        )
        scratch = [pltpu.VMEM((2, t, tn), out_dtype), pltpu.SemaphoreType.DMA((2,))]
    else:
        kern, out_spec, sem = (
            _kernel,
            pl.BlockSpec((t, tn), lambda j, li_ref: (0, j)),
            "parallel",
        )
        scratch = []
    return pl.pallas_call(
        kern,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(n // tn,),
            in_specs=[x_spec, w_spec],
            out_specs=out_spec,
            scratch_shapes=scratch,
        ),
        out_shape=(pltpu.HBM if hbm_out else jax.ShapeDtypeStruct)((t, n), out_dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=(sem,), vmem_limit_bytes=_VMEM_LIMIT
        ),
        name="stacked_mm_hbm" if hbm_out else "stacked_mm",
        interpret=env_bool("Q38JAX_PALLAS_INTERPRET", False),
    )(jnp.asarray(li, jnp.int32).reshape(1), x, w)


_NT = (((1,), (1,)), ((), ()))


def _many_kernel(li_ref, x_ref, *refs):
    del li_ref
    n = len(refs) // 2
    for w_ref, o_ref in zip(refs[:n], refs[n:]):
        o_ref[...] = jax.lax.dot_general(
            x_ref[...], w_ref[...], _NT, preferred_element_type=F32
        ).astype(o_ref.dtype)


def stacked_mm_many(
    x: jax.Array, ws: tuple[jax.Array, ...], li: jax.Array, out_dtype=F32
) -> tuple[jax.Array, ...]:
    """x @ w[li].T for several small weights [L, N_i, K] in one kernel (one read of x).
    Lane-dense: [L, K, N_i] stacks got a K-minor parameter layout and a relayout copy
    per step."""
    t, k = x.shape
    if any(w.shape[2] != k for w in ws):
        raise ValueError(f"stacked_mm_many: x {x.shape}, w {[w.shape for w in ws]}")
    return tuple(
        pl.pallas_call(
            _many_kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(1,),
                in_specs=[pl.BlockSpec((t, k), lambda j, m: (0, 0))]
                + [
                    pl.BlockSpec((None, w.shape[1], k), lambda j, m: (m[0], 0, 0))
                    for w in ws
                ],
                out_specs=[
                    pl.BlockSpec((t, w.shape[1]), lambda j, m: (0, 0)) for w in ws
                ],
            ),
            out_shape=[jax.ShapeDtypeStruct((t, w.shape[1]), out_dtype) for w in ws],
            compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_VMEM_LIMIT),
            name="stacked_mm_many",
            interpret=env_bool("Q38JAX_PALLAS_INTERPRET", False),
        )(jnp.asarray(li, jnp.int32).reshape(1), x, *ws)
    )


def wmm_many(
    x: jax.Array, ws: tuple[jax.Array, ...], li: int | jax.Array, out_dtype=F32
) -> tuple[jax.Array, ...]:
    """x @ w[li].T for several small weights [L, N_i, K]: one XLA dot on the
    concatenated w[li] for a static li, else stacked_mm_many (a traced li would
    concatenate per call)."""
    if _static(li):
        y = jax.lax.dot_general(
            x, jnp.concatenate([w[li] for w in ws], 0), _NT, preferred_element_type=F32
        ).astype(out_dtype)
        return tuple(
            jnp.split(y, list(itertools.accumulate(w.shape[1] for w in ws[:-1])), -1)
        )
    return stacked_mm_many(x, ws, li, out_dtype)


def _mv_kernel(li_ref, x_ref, w_hbm, o_ref, w_ref, sem):
    # One row by DMA from the stack, pinned to HBM: XLA otherwise copied the stack to
    # VMEM per call.
    cp = pltpu.make_async_copy(w_hbm.at[li_ref[0]], w_ref, sem)
    cp.start()
    cp.wait()
    w8 = jnp.broadcast_to(w_ref[...], (8, w_ref.shape[-1]))  # MXU LHS takes >= 8 rows
    o_ref[...] = jax.lax.dot_general(w8, x_ref[...], _NT, preferred_element_type=F32)[
        :1
    ]


def stacked_mv(x: jax.Array, w: jax.Array, li: jax.Array) -> jax.Array:
    """x [T, K] @ w[li] as f32 [T]; w [L, 1, K] (lane-dense), or [L, K, 1], reshaped
    here (a relayout: inside a loop, pass it pre-shaped)."""
    t, k = x.shape
    if w.shape[1:] not in ((k, 1), (1, k)):
        raise ValueError(f"stacked_mv: x {x.shape}, w {w.shape}")
    return pl.pallas_call(
        _mv_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[
                pl.BlockSpec((t, k), lambda j, m: (0, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=pl.BlockSpec((1, t), lambda j, m: (0, 0)),
            scratch_shapes=[pltpu.VMEM((1, k), w.dtype), pltpu.SemaphoreType.DMA(())],
        ),
        out_shape=jax.ShapeDtypeStruct((1, t), F32),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_VMEM_LIMIT),
        name="stacked_mv",
        interpret=env_bool("Q38JAX_PALLAS_INTERPRET", False),
    )(
        jnp.asarray(li, jnp.int32).reshape(1),
        x,
        pltpu.with_memory_space_constraint(w.reshape(w.shape[0], 1, k), pltpu.HBM),
    )[0]


def wmv(x: jax.Array, w: jax.Array, li: int | jax.Array) -> jax.Array:
    """x @ w[li] (w as stacked_mv takes it) as f32 [T]: XLA for a static li, else
    stacked_mv."""
    if _static(li):
        return jnp.dot(x, w[li].reshape(-1, 1), preferred_element_type=F32)[:, 0]
    return stacked_mv(x, w, li)


def wmm(
    x: jax.Array,
    w: jax.Array,
    li: int | jax.Array,
    out_dtype=F32,
    hbm_out: bool = False,
) -> jax.Array:
    """x @ w[li] (f32 accumulation) as out_dtype: XLA for a static li, else
    stacked_mm."""
    if _static(li):
        return jnp.dot(x, w[li], preferred_element_type=F32).astype(out_dtype)
    return stacked_mm(x, w, li, out_dtype, hbm_out=hbm_out)
