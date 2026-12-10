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
"""Per-channel FP8 matmul for decode-sized activations, weight streamed from HBM.

Computes ``xla_quantized_matmul(x, w_q, w_s)`` (``util.py``): ``x`` [m, k] bf16
is quantized per row to FP8 E4M3, multiplied by the K-major FP8 weight
``w_q`` [k, n] on the MXU with float32 accumulation, and scaled by the row
scale and the per-column ``w_s`` [n]. At a few rows the call is bound by
reading the weight from HBM; this kernel reads it in contiguous row tiles
through a VMEM ring with ``_NBUF`` copies in flight, started right after the
small activation and scale copies, and quantizes ``x`` while they land.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

FP8 = jnp.float8_e4m3fn
# Largest activation row count routed here (the decode token buckets).
MAX_ROWS = 32
_LANES = 128
# Weight bytes per ring slot, and slots in flight.
_TILE_BYTES = 2 * 1024 * 1024
_NBUF = 4
_NN = (((1,), (0,)), ((), ()))


def _tile_rows(k: int, n: int) -> int:
    """The largest lane-multiple row count dividing k whose tile fits _TILE_BYTES."""
    rows = max(_LANES, _TILE_BYTES // n // _LANES * _LANES)
    while k % rows:
        rows -= _LANES
    return rows


def supports(x: jax.Array, w_q: jax.Array, w_s: jax.Array) -> bool:
    """Whether the kernel takes this call: 1..MAX_ROWS bf16 rows, a lane-aligned
    FP8 E4M3 K-major weight and one scale per output column."""
    m, k = x.shape
    k_w, n = w_q.shape
    return (
        1 <= m <= MAX_ROWS
        and x.dtype == jnp.bfloat16
        and w_q.dtype == FP8
        and k_w == k
        and k % _LANES == 0
        and n % _LANES == 0
        and w_s.shape == (n,)
    )


def _quantize_rows(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """util.quantize_tensor's per-row FP8 quantization, in the form XLA compiles it."""
    q_max = float(jnp.finfo(FP8).max)
    scale = jnp.max(jnp.abs(x), axis=1, keepdims=True).astype(jnp.float32)
    scale = scale * jnp.float32(1.0 / q_max)
    scale = jnp.where(scale == 0, jnp.float32(1.0), scale)
    x_q = jnp.clip(x.astype(jnp.float32) * (jnp.float32(1.0) / scale), -q_max, q_max)
    return x_q.astype(FP8), scale


def _kernel(
    x_hbm,
    ws_hbm,
    w_hbm,
    o_hbm,
    x_v,
    ws_v,
    o_v,
    io_sem,
    xq_v,
    xs_v,
    wbuf,
    sem,
    acc,
    *,
    rows,
    n_tiles,
):
    def weight_copy(j):
        slot = j % _NBUF
        return pltpu.make_async_copy(
            w_hbm.at[pl.ds(j * rows, rows), :], wbuf.at[slot], sem.at[slot]
        )

    x_copy = pltpu.make_async_copy(x_hbm, x_v, io_sem.at[0])
    ws_copy = pltpu.make_async_copy(ws_hbm, ws_v, io_sem.at[1])
    x_copy.start()
    ws_copy.start()
    for j in range(min(_NBUF, n_tiles)):
        weight_copy(j).start()
    x_copy.wait()
    xq_v[...], xs_v[...] = _quantize_rows(x_v[...])
    # Unrolled: slots and lane offsets are static.
    for j in range(n_tiles):
        weight_copy(j).wait()
        y = jax.lax.dot_general(
            xq_v[:, pl.ds(j * rows, rows)],
            wbuf[j % _NBUF],
            _NN,
            preferred_element_type=jnp.float32,
        )
        if j == 0:
            acc[...] = y
        else:
            acc[...] += y
        if j + _NBUF < n_tiles:
            weight_copy(j + _NBUF).start()
    # The scale is first read here: its copy lands under the weight stream.
    ws_copy.wait()
    o_v[...] = (acc[...] * xs_v[...] * ws_v[...]).astype(o_v.dtype)
    out_copy = pltpu.make_async_copy(o_v, o_hbm, io_sem.at[2])
    out_copy.start()
    out_copy.wait()


@functools.cache
def _build(m: int, k: int, n: int):
    rows = _tile_rows(k, n)
    n_tiles = k // rows
    any_space = pl.BlockSpec(memory_space=pl.ANY)
    scratch = [
        pltpu.VMEM((m, k), jnp.bfloat16),  # x
        pltpu.VMEM((1, n), jnp.float32),  # w_s
        pltpu.VMEM((m, n), jnp.bfloat16),  # out
        pltpu.SemaphoreType.DMA((3,)),
        pltpu.VMEM((m, k), FP8),  # quantized x
        pltpu.VMEM((m, 1), jnp.float32),  # row scale
        pltpu.VMEM((_NBUF, rows, n), FP8),  # weight ring
        pltpu.SemaphoreType.DMA((_NBUF,)),
        pltpu.VMEM((m, n), jnp.float32),  # accumulator
    ]
    # Rows padded to the 32-row FP8 sublane tile, plus headroom for Mosaic.
    pm = -(-m // 32) * 32
    vmem = _NBUF * rows * n + pm * k * 3 + pm * n * 6 + 8 * n * 4 + (4 << 20)
    return pl.pallas_call(
        functools.partial(_kernel, rows=rows, n_tiles=n_tiles),
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
        in_specs=[any_space, any_space, any_space],
        out_specs=any_space,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem),
        name=f"fp8_stream_matmul_m{m}_k{k}_n{n}_r{rows}",
    )


def fp8_stream_matmul(x: jax.Array, w_q: jax.Array, w_s: jax.Array) -> jax.Array:
    """``xla_quantized_matmul(x, w_q, w_s)`` for a call ``supports`` accepts.

    The weight and its scale are pinned to HBM, where the kernel copies them
    from: XLA would otherwise copy them into VMEM before the kernel starts, in
    full for a weight that fits, and as an exposed copy for the scale.
    """
    if not supports(x, w_q, w_s):
        raise ValueError(
            f"fp8_stream_matmul does not take x {x.shape} {x.dtype}, "
            f"w_q {w_q.shape} {w_q.dtype}, w_s {w_s.shape}"
        )
    m, k = x.shape
    n = w_q.shape[1]
    hbm = pltpu.MemorySpace.HBM
    w_q = pltpu.with_memory_space_constraint(w_q, hbm)
    w_s = pltpu.with_memory_space_constraint(w_s.reshape(1, n).astype(jnp.float32), hbm)
    return _build(m, k, n)(x, w_s, w_q)
