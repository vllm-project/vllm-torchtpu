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
"""W4A16 dense matmul for the Qwen3.8 FP4 decode step (QWEN4_EXP_FP4_DENSE).

`y[m, n] = (sum_k x[m, k] * e2m1(w[k, n])) * s[n]`: bf16 activations, a K-major
native FP4 weight (`float4_e2m1fn [K, N]`, torch `float4_e2m1fn_x2 [K, N // 2]`, see
fp4pc.quant_kn) and an f32 scale per output channel. The weight tile streams from
HBM as fp4 and widens in VMEM (exact in e4m3 and bf16); the dot accumulates in f32
and the scale applies once per output tile. Activations are not quantized.

This module deliberately omits `from __future__ import annotations`: torch_tpu's
`pallas.jax_op` inspects the JAX function's signature.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# "e4m3": bf16 x e4m3 dot (the megakernel's TwoRing.mm feed); "bf16": widen to bf16.
MODES = ("e4m3", "bf16")


def _pick(n: int, cands: tuple[int, ...]) -> int:
    for c in cands:
        if n % c == 0:
            return c
    return n


def tiles(m: int, k: int, n: int) -> tuple[int, int, int]:
    """(tm, tk, tn): one M block for decode sizes, K whole up to 4096, N <= 512."""
    tm = m if m <= 1024 else 512
    tk = k if k <= 4096 else _pick(k, (2048, 1024, 512))
    tn = _pick(n, (512, 256, 128)) if n % 128 == 0 else n
    return tm, tk, tn


def _kernel(x_ref, w_ref, s_ref, o_ref, acc_ref, *, mode: str, nk: int):
    kk = pl.program_id(2)

    @pl.when(kk == 0)
    def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    w = w_ref[...].astype(jnp.float8_e4m3fn)
    if mode == "bf16":
        w = w.astype(jnp.bfloat16)
    acc_ref[...] += jax.lax.dot_general(
        x_ref[...],
        w,
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )

    @pl.when(kk == nk - 1)
    def _():
        o_ref[...] = (acc_ref[...] * s_ref[...]).astype(o_ref.dtype)


def fp4_matmul(x: jax.Array, w: jax.Array, s: jax.Array, *, mode: str = "e4m3") -> jax.Array:
    """`x` bf16 `[M, K]`, `w` float4_e2m1fn `[K, N]`, `s` f32 `[N]` -> bf16 `[M, N]`."""
    if mode not in MODES:
        raise ValueError(f"fp4_matmul: mode {mode!r} not in {MODES}")
    m, k = x.shape
    k2, n = w.shape
    if k2 != k or s.shape != (n,):
        raise ValueError(f"fp4_matmul: x {x.shape} w {w.shape} s {s.shape}")
    if w.dtype != jnp.float4_e2m1fn:
        raise ValueError(f"fp4_matmul: weight dtype {w.dtype}, want float4_e2m1fn")
    tm, tk, tn = tiles(m, k, n)
    nk = k // tk
    grid = (pl.cdiv(m, tm), n // tn, nk)
    return pl.pallas_call(
        functools.partial(_kernel, mode=mode, nk=nk),
        out_shape=jax.ShapeDtypeStruct((m, n), x.dtype),
        grid=grid,
        in_specs=[
            pl.BlockSpec((tm, tk), lambda i, j, kk: (i, kk)),
            pl.BlockSpec((tk, tn), lambda i, j, kk: (kk, j)),
            pl.BlockSpec((1, tn), lambda i, j, kk: (0, j)),
        ],
        out_specs=pl.BlockSpec((tm, tn), lambda i, j, kk: (i, j)),
        scratch_shapes=[pltpu.VMEM((tm, tn), jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        name=f"q38_fp4_linear_{mode}",
    )(x, w, s.reshape(1, n).astype(jnp.float32))


def fp4_linear_jax(x: jax.Array, w: jax.Array, s: jax.Array) -> jax.Array:
    """The registered op: leading dims of `x` flattened, mode e4m3."""
    lead = x.shape[:-1]
    y = fp4_matmul(x.reshape(-1, x.shape[-1]), w, s, mode="e4m3")
    return y.reshape(*lead, w.shape[1])


def fp4_linear_bf16_jax(x: jax.Array, w: jax.Array, s: jax.Array) -> jax.Array:
    lead = x.shape[:-1]
    y = fp4_matmul(x.reshape(-1, x.shape[-1]), w, s, mode="bf16")
    return y.reshape(*lead, w.shape[1])
