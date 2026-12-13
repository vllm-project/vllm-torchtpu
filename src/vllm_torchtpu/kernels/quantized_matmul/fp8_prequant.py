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
"""Per-channel FP8 linear on a pre-quantized activation, for prefill-sized rows
(Pallas): ``bf16((f32(x_q @ w_q) * x_scale) * w_scale)``, the arithmetic of
``util.xla_prequantized_matmul``.

Each grid step contracts the whole K in one dot, so the f32 accumulation runs
in the same order as XLA's fusion of that function (bit for bit on the shapes
the tests check). The weight's column block stays in VMEM while the row blocks
stream past it.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Row x column block, measured fastest of 512x512, 256x1024, 512x768, 1024x512
# and 512x1024 for [4096, 16384] x [16384, 6144] fp8 on tpu7x.
BLOCK_ROWS = 512
BLOCK_COLS = 1024


LANES = 128


def _blocks(m: int, k: int, n: int, itemsize: int, vmem: int) -> tuple[int, int]:
    """The largest row and column blocks (in that order of preference) whose
    double-buffered x and w blocks, f32 product and output fit ``vmem``."""
    for tm in (BLOCK_ROWS, BLOCK_ROWS // 2, LANES):
        for tn in (BLOCK_COLS, 768, 512, 256, LANES):
            need = 2 * (tm * k + k * tn) * itemsize + 3 * tm * tn * 4
            if m % tm == 0 and n % tn == 0 and need <= vmem:
                return tm, tn
    raise ValueError(
        f"prequantized_matmul_pallas: no block of [{m}, {k}] x [{k}, {n}] fits "
        f"{vmem} bytes of VMEM"
    )


def can_use_prequantized_matmul_pallas(m: int, k: int, n: int) -> bool:
    """Whether ``[m, k] x [k, n]`` is lane-aligned for ``prequantized_matmul_pallas``
    (shapes only: callable at trace time of a torch graph)."""
    return m % LANES == 0 and k % LANES == 0 and n % LANES == 0


def _kernel(x_ref, w_ref, xs_ref, ws_ref, o_ref):
    acc = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)
    acc = acc * xs_ref[...]
    acc = acc * ws_ref[...]
    o_ref[...] = acc.astype(o_ref.dtype)


@functools.partial(jax.jit, static_argnames=("out_dtype", "interpret"))
def prequantized_matmul_pallas(
    x_q: jax.Array,
    x_scale: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
    out_dtype: jnp.dtype = jnp.bfloat16,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """x_q: [m, k] quantized activation; x_scale: [m, 1] f32; w_q: [k, n];
    w_scale: [n] f32. Returns [m, n] in ``out_dtype``."""
    m, k = x_q.shape
    n = w_q.shape[1]
    if not can_use_prequantized_matmul_pallas(m, k, n):
        raise ValueError(
            f"prequantized_matmul_pallas: unaligned [{m}, {k}] x [{k}, {n}]"
        )
    vmem = pltpu.get_tpu_info().vmem_capacity_bytes * 7 // 8
    tm, tn = _blocks(m, k, n, w_q.dtype.itemsize, vmem)
    return pl.pallas_call(
        _kernel,
        # Column blocks outer: each weight block is read from HBM once.
        grid=(n // tn, m // tm),
        in_specs=[
            pl.BlockSpec((tm, k), lambda j, i: (i, 0)),
            pl.BlockSpec((k, tn), lambda j, i: (0, j)),
            pl.BlockSpec((tm, 1), lambda j, i: (i, 0)),
            pl.BlockSpec((1, tn), lambda j, i: (0, j)),
        ],
        out_specs=pl.BlockSpec((tm, tn), lambda j, i: (i, j)),
        out_shape=jax.ShapeDtypeStruct((m, n), out_dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=vmem,
        ),
        interpret=interpret,
        name=f"fp8_prequant_matmul_m{m}_n{n}_k{k}",
    )(x_q, w_q, x_scale, w_scale.reshape(1, n).astype(jnp.float32))
