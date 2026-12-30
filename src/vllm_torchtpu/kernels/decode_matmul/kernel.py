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
"""``x [M, K] @ w [K, N]`` for a few rows against a K-major weight in HBM.

At decode row counts the matmul is a weight stream. This kernel copies ``w``
in chunks of ``_K_CHUNK`` contiguous rows through ``_NUM_BUFFERS`` VMEM slots,
issuing each chunk's copy ``_NUM_BUFFERS`` chunks ahead, and accumulates
``x[:, chunk] @ w[chunk]`` in f32 while later chunks are in flight. Every
weight element enters the MXU through a plain (untransposed) push.

Measured on one tpu7x TensorCore, bf16 ``[32, 4096] @ [4096, 3328]`` with
three distinct weights per timed call (so none stays in VMEM), median of
3 runs: 32.0 us for this kernel vs 35.8 us for XLA's dot on the same K-major
weight and 40.3 us for XLA's dot on the N-major copy of it.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Rows of w per copy, and copies in flight. 128 x 8 was the fastest of
# 128 x 8, 256 x 4, 256 x 6 and 512 x 4 on the shape above (tpu7x; one
# entry until another shape or chip is measured).
_K_CHUNK = 128
_NUM_BUFFERS = 8
# Largest row count the kernel takes. Past a few hundred rows the matmul is
# MXU bound and XLA's tiled dot is the right tool.
DECODE_MATMUL_MAX_ROWS = 64
# VMEM the weight slots may take: the slots hold _NUM_BUFFERS chunks of
# [_K_CHUNK, N], so this bounds N (32 MiB: N <= 16384 in bf16).
_WEIGHT_VMEM_BYTES = 32 << 20
# VMEM for the resident x [rows, K] and f32 accumulator [rows, N], which the
# limit's 8 MiB headroom covers.
_RESIDENT_VMEM_BYTES = 6 << 20


def supports_decode_matmul(
    rows: int, k: int, n: int, dtype: jax.typing.DTypeLike
) -> bool:
    """Whether ``decode_matmul`` takes an ``[rows, k] @ [k, n]`` matmul in ``dtype``.

    Only bf16 is measured.
    """
    return (
        jnp.dtype(dtype) == jnp.bfloat16
        and 0 < rows <= DECODE_MATMUL_MAX_ROWS
        and rows % 16 == 0
        and k % _K_CHUNK == 0
        and n % 128 == 0
        and _NUM_BUFFERS * _K_CHUNK * n * jnp.dtype(dtype).itemsize
        <= _WEIGHT_VMEM_BYTES
        and rows * (k * jnp.dtype(dtype).itemsize + n * 4) <= _RESIDENT_VMEM_BYTES
    )


def _kernel(x_ref, w_hbm, o_ref, w_vmem, sems, *, num_chunks: int, num_buffers: int):
    def copy(c):
        slot = c % num_buffers
        return pltpu.make_async_copy(
            w_hbm.at[pl.ds(c * _K_CHUNK, _K_CHUNK)], w_vmem.at[slot], sems.at[slot]
        )

    for c in range(num_buffers):
        copy(c).start()
    acc = None
    for c in range(num_chunks):
        copy(c).wait()
        part = jnp.dot(
            x_ref[:, pl.ds(c * _K_CHUNK, _K_CHUNK)],
            w_vmem[c % num_buffers],
            preferred_element_type=jnp.float32,
        )
        acc = part if acc is None else acc + part
        if c + num_buffers < num_chunks:
            copy(c + num_buffers).start()
    o_ref[...] = acc.astype(o_ref.dtype)


@jax.jit
def decode_matmul(x: jax.Array, w: jax.Array) -> jax.Array:
    """``x [M, K] @ w [K, N]`` in ``x.dtype``, accumulated in f32.

    ``w`` must be K-major (row-major ``[K, N]``) in HBM; see
    ``supports_decode_matmul`` for the shapes it takes.
    """
    rows, k = x.shape
    n = w.shape[1]
    if (
        w.shape[0] != k
        or w.dtype != x.dtype
        or not supports_decode_matmul(rows, k, n, x.dtype)
    ):
        raise ValueError(f"decode_matmul does not take {x.shape} @ {w.shape}")
    num_chunks = k // _K_CHUNK
    num_buffers = min(_NUM_BUFFERS, num_chunks)
    w_bytes = num_buffers * _K_CHUNK * n * w.dtype.itemsize
    return pl.pallas_call(
        functools.partial(_kernel, num_chunks=num_chunks, num_buffers=num_buffers),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
        out_shape=jax.ShapeDtypeStruct((rows, n), x.dtype),
        scratch_shapes=[
            pltpu.VMEM((num_buffers, _K_CHUNK, n), w.dtype),
            pltpu.SemaphoreType.DMA((num_buffers,)),
        ],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=w_bytes + (8 << 20)),
    )(x, pltpu.with_memory_space_constraint(w, pltpu.HBM))
