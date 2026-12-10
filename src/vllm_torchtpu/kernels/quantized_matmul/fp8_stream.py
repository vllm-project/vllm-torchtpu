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

Computes what ``xla_quantized_matmul(x, w_q, w_s)`` (``util.py``) computes, not
bit for bit (the row scale stays float32, and the K tiles accumulate in another
order): ``x`` [m, k] bf16 is quantized per row to FP8 E4M3, multiplied by the
K-major FP8 weight ``w_q`` [k, n] on the MXU with float32 accumulation, and
scaled by the row scale and the per-column ``w_s`` [n]. At a few rows the call
is bound by reading the weight from HBM; this kernel reads it in contiguous row
tiles through a VMEM ring with ``_NBUF`` copies in flight, started right after the
small activation and scale copies, and quantizes ``x`` while they land.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.megablox.gmm_v2 import silu_and_mul_bf16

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


# Cap on the VMEM one call plans, below the 64 MiB of a tpu7x TensorCore.
_MAX_VMEM_BYTES = 40 * 1024 * 1024


def _vmem_bytes(m: int, k: int, n: int) -> int:
    """VMEM of one fp8_stream_matmul call, rows padded to the 32-row FP8 tile,
    plus headroom for Mosaic."""
    pm = -(-m // 32) * 32
    return (
        _NBUF * _tile_rows(k, n) * n + pm * k * 3 + pm * n * 6 + 8 * n * 4 + (4 << 20)
    )


def _weight_supported(k: int, w_q: jax.Array, w_s: jax.Array) -> bool:
    """A lane-aligned FP8 E4M3 K-major [k, n] weight with one scale per column."""
    return (
        w_q.dtype == FP8
        and w_q.shape[0] == k
        and k % _LANES == 0
        and w_q.shape[1] % _LANES == 0
        and w_s.shape == (w_q.shape[1],)
    )


def supports(x: jax.Array, w_q: jax.Array, w_s: jax.Array) -> bool:
    """Whether fp8_stream_matmul takes this call: 1..MAX_ROWS bf16 rows, a
    supported weight and a VMEM plan under _MAX_VMEM_BYTES."""
    m, k = x.shape
    return (
        1 <= m <= MAX_ROWS
        and x.dtype == jnp.bfloat16
        and _weight_supported(k, w_q, w_s)
        and _vmem_bytes(m, k, w_q.shape[1]) <= _MAX_VMEM_BYTES
    )


def _quantize_rows(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Per-row FP8 quantization as util.quantize_tensor, with a float32 scale."""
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
    return pl.pallas_call(
        functools.partial(_kernel, rows=rows, n_tiles=n_tiles),
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
        in_specs=[any_space, any_space, any_space],
        out_specs=any_space,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_vmem_bytes(m, k, n)),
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


def _gated_mlp_kernel(
    x_hbm,
    s1_hbm,
    w1_hbm,
    s2_hbm,
    w2_hbm,
    o_hbm,
    x_v,
    s1_v,
    s2_v,
    o_v,
    io_sem,
    xq_v,
    xs_v,
    hq_v,
    hs_v,
    w1buf,
    w2buf,
    sem1,
    sem2,
    acc1,
    acc2,
    *,
    rows1,
    n1,
    rows2,
    n2,
):
    def weight_copy(g):
        """Copy of tile g of the gate_up tiles followed by the down tiles."""
        if g < n1:
            w, rows, buf, sem, j = w1_hbm, rows1, w1buf, sem1, g
        else:
            w, rows, buf, sem, j = w2_hbm, rows2, w2buf, sem2, g - n1
        slot = j % _NBUF
        return pltpu.make_async_copy(
            w.at[pl.ds(j * rows, rows), :], buf.at[slot], sem.at[slot]
        )

    total = n1 + n2
    copies = [
        pltpu.make_async_copy(src, dst, io_sem.at[i])
        for i, (src, dst) in enumerate(((x_hbm, x_v), (s1_hbm, s1_v), (s2_hbm, s2_v)))
    ]
    for c in copies:
        c.start()
    for g in range(min(_NBUF, total)):
        weight_copy(g).start()
    copies[0].wait()
    xq_v[...], xs_v[...] = _quantize_rows(x_v[...])

    def stream(first, count, rows, lhs, buf, acc):
        for j in range(count):
            g = first + j
            weight_copy(g).wait()
            y = jax.lax.dot_general(
                lhs[:, pl.ds(j * rows, rows)],
                buf[j % _NBUF],
                _NN,
                preferred_element_type=jnp.float32,
            )
            if j == 0:
                acc[...] = y
            else:
                acc[...] += y
            if g + _NBUF < total:
                weight_copy(g + _NBUF).start()

    stream(0, n1, rows1, xq_v, w1buf, acc1)
    # Each scale is first read in its epilogue: its copy lands under the stream.
    copies[1].wait()
    # The unfused path writes gate|up as bf16 and quantizes SiluAndMul's output.
    h = (acc1[...] * xs_v[...] * s1_v[...]).astype(jnp.bfloat16)
    inter = h.shape[1] // 2
    hq_v[...], hs_v[...] = _quantize_rows(silu_and_mul_bf16(h[:, :inter], h[:, inter:]))
    stream(n1, n2, rows2, hq_v, w2buf, acc2)
    copies[2].wait()
    o_v[...] = (acc2[...] * hs_v[...] * s2_v[...]).astype(o_v.dtype)
    out_copy = pltpu.make_async_copy(o_v, o_hbm, io_sem.at[3])
    out_copy.start()
    out_copy.wait()


def supports_gated_mlp(
    x: jax.Array, w1: jax.Array, s1: jax.Array, w2: jax.Array, s2: jax.Array
) -> bool:
    """Whether fp8_stream_gated_mlp takes these operands: a supported gate|up
    linear whose lane-aligned halves feed a supported down linear, with a VMEM
    plan under _MAX_VMEM_BYTES."""
    m, h = x.shape
    n1, n2 = w1.shape[1], w2.shape[1]
    return (
        supports(x, w1, s1)
        and (n1 // 2) % _LANES == 0
        and _weight_supported(n1 // 2, w2, s2)
        and _gated_mlp_vmem_bytes(m, h, n1, n2) <= _MAX_VMEM_BYTES
    )


def _gated_mlp_vmem_bytes(m: int, h: int, n1: int, n2: int) -> int:
    """VMEM of one fp8_stream_gated_mlp call (see _vmem_bytes)."""
    inter = n1 // 2
    pm = -(-m // 32) * 32
    return (
        _NBUF * (_tile_rows(h, n1) * n1 + _tile_rows(inter, n2) * n2)
        + pm * (h * 3 + inter * 4 + n1 * 8 + n2 * 6)
        + 8 * (n1 + n2) * 4
        + (4 << 20)
    )


@functools.cache
def _build_gated_mlp(m: int, h: int, n1: int, n2: int):
    inter = n1 // 2
    rows1, rows2 = _tile_rows(h, n1), _tile_rows(inter, n2)
    any_space = pl.BlockSpec(memory_space=pl.ANY)
    scratch = [
        pltpu.VMEM((m, h), jnp.bfloat16),  # x
        pltpu.VMEM((1, n1), jnp.float32),  # gate_up scale
        pltpu.VMEM((1, n2), jnp.float32),  # down scale
        pltpu.VMEM((m, n2), jnp.bfloat16),  # out
        pltpu.SemaphoreType.DMA((4,)),
        pltpu.VMEM((m, h), FP8),  # quantized x
        pltpu.VMEM((m, 1), jnp.float32),
        pltpu.VMEM((m, inter), FP8),  # quantized activation
        pltpu.VMEM((m, 1), jnp.float32),
        pltpu.VMEM((_NBUF, rows1, n1), FP8),  # gate_up weight ring
        pltpu.VMEM((_NBUF, rows2, n2), FP8),  # down weight ring
        pltpu.SemaphoreType.DMA((_NBUF,)),
        pltpu.SemaphoreType.DMA((_NBUF,)),
        pltpu.VMEM((m, n1), jnp.float32),  # gate_up accumulator
        pltpu.VMEM((m, n2), jnp.float32),  # down accumulator
    ]
    return pl.pallas_call(
        functools.partial(
            _gated_mlp_kernel,
            rows1=rows1,
            n1=h // rows1,
            rows2=rows2,
            n2=inter // rows2,
        ),
        out_shape=jax.ShapeDtypeStruct((m, n2), jnp.bfloat16),
        in_specs=[any_space] * 5,
        out_specs=any_space,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=_gated_mlp_vmem_bytes(m, h, n1, n2)
        ),
        name=f"fp8_stream_gated_mlp_m{m}_h{h}_i{inter}_n{n2}",
    )


def fp8_stream_gated_mlp(
    x: jax.Array, w1: jax.Array, s1: jax.Array, w2: jax.Array, s2: jax.Array
) -> jax.Array:
    """``down(SiluAndMul(gate_up(x)))`` for per-channel FP8 linears in one call.

    ``w1`` [h, 2 * inter] is the merged gate|up weight and ``w2`` [inter, n]
    the down weight, both K-major and pinned to HBM with their scales; the
    down weight's first tiles stream while the gate_up tail and the activation
    are computed.
    """
    if not supports_gated_mlp(x, w1, s1, w2, s2):
        raise ValueError(
            f"fp8_stream_gated_mlp does not take x {x.shape} {x.dtype}, "
            f"w1 {w1.shape} {w1.dtype}, w2 {w2.shape} {w2.dtype}"
        )
    m, h = x.shape
    n1, n2 = w1.shape[1], w2.shape[1]
    pin = functools.partial(
        pltpu.with_memory_space_constraint, memory_space=pltpu.MemorySpace.HBM
    )
    return _build_gated_mlp(m, h, n1, n2)(
        x,
        pin(s1.reshape(1, n1).astype(jnp.float32)),
        pin(w1),
        pin(s2.reshape(1, n2).astype(jnp.float32)),
        pin(w2),
    )
