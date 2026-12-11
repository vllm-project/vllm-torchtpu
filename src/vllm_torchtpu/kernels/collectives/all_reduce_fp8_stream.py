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
"""TP all-reduce, residual add and RMSNorm, then an FP8 weight-streaming
matmul or gated MLP, in one Pallas call.

At decode a dense layer's row-parallel output is all-reduced, added to the
residual and RMS-normalized before the next linear reads it. Run as separate
ops, the all-reduce (small_all_reduce: ~14 us at 16 rows over 8 tpu7x ranks,
bound on cross-chip DMA latency) moves almost no HBM bytes, and the linear
after it then streams its whole weight from HBM. Here the weight tiles the
linear reads first are copied into VMEM from kernel entry, under the
all-reduce, and the rest stream through a 4-deep ring as in `fp8_stream`:

  entry     the first `prefix` weight tiles, the residual, the norm weight
            and the weight scales start copying into VMEM;
  reduce    small_all_reduce's two rounds, gathering the sum into VMEM;
  norm      residual += sum (rounded to bf16, written back as the new
            residual), then RMSNorm in f32 with the weight multiply in f32
            (ir_ops.fused_add_rms_norm), then per-row FP8 quantization;
  stream    the weight tiles in order, `fp8_stream._NBUF` copies in flight
            past the prefix; a gated MLP applies SiluAndMul to the gate|up
            product, quantizes it and streams the down weight next.

The all-reduce's arithmetic is small_all_reduce's (an f32 sum in rank order
rounded to bf16 once), so the residual matches the unfused ops bit for bit;
the linear's matches `fp8_stream`.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives import small_all_reduce as sar
from vllm_torchtpu.kernels.megablox.gmm_v2 import silu_and_mul_bf16
from vllm_torchtpu.kernels.quantized_matmul import fp8_stream

BF16, F32, FP8 = jnp.bfloat16, jnp.float32, fp8_stream.FP8
_NBUF = fp8_stream._NBUF
# VMEM one call may plan: the weight prefix is sized to fill it.
_MAX_VMEM_BYTES = 48 * 1024 * 1024


def _plan(m: int, h: int, n1: int, n2: int | None, max_prefix: int | None = None):
    """(rows1, tiles1, rows2, tiles2, prefix, vmem_bytes) of one call.

    A plain matmul (n2 None) holds its whole weight; a gated MLP holds as
    many gate|up tiles as fit `_MAX_VMEM_BYTES` beside the down ring, and
    leaves `_NBUF` gate|up tiles to stream after the prefix.
    """
    pm = -(-m // 32) * 32
    rows1 = fp8_stream._tile_rows(h, n1)
    tiles1 = h // rows1
    n = n1 if n2 is None else n2
    fixed = (
        sar.vmem_limit_bytes(8, pm, h) // 2  # all-reduce scratch, 8 ranks at most
        + pm * h * (2 + 2 + 2 + 1 + 8)  # sum, residual, normed, FP8 rows, f32 temps
        + pm * (n1 * 4 + n * 6)  # accumulator, output
        + 8 * (h + n1 + n) * 4
        + (4 << 20)
    )
    tile1 = rows1 * n1
    if n2 is None:
        return rows1, tiles1, 0, 0, tiles1, fixed + tiles1 * tile1
    inter = n1 // 2
    rows2 = fp8_stream._tile_rows(inter, n2)
    fixed += _NBUF * rows2 * n2 + pm * inter * 5
    prefix = min((_MAX_VMEM_BYTES - fixed) // tile1, tiles1 - _NBUF)
    if max_prefix is not None:
        prefix = min(prefix, max_prefix)
    prefix = max(prefix, 0)
    slots = max(prefix, _NBUF)
    return rows1, tiles1, rows2, inter // rows2, prefix, fixed + slots * tile1


def supports(n: int, m: int, h: int, n1: int, n2: int | None = None) -> bool:
    """Whether one call takes m rows of hidden size h over n ranks, into an
    FP8 [h, n1] matmul or, given n2, a gated MLP with a [h, n1] gate|up and a
    [n1 / 2, n2] down weight: the all-reduce's geometry at m padded to whole
    bf16 row tiles, at most fp8_stream.MAX_ROWS rows, lane-aligned weights
    and a VMEM plan under _MAX_VMEM_BYTES."""
    mp = -(-m // sar.tile_rows()) * sar.tile_rows()
    lanes = fp8_stream._LANES
    if not (
        1 <= m <= fp8_stream.MAX_ROWS
        and sar.supported(n, mp, h, BF16)
        and h % lanes == 0
        and n1 % lanes == 0
    ):
        return False
    if n2 is not None and ((n1 // 2) % lanes or n2 % lanes):
        return False
    return _plan(mp, h, n1, n2)[-1] <= _MAX_VMEM_BYTES


def _operands_supported(n, x, norm_w, w1, s1, w2, s2) -> bool:
    m, h = x.shape
    n1 = w1.shape[1]
    n2 = None if w2 is None else w2.shape[1]
    weights = [(h, w1, s1)] + ([] if w2 is None else [(n1 // 2, w2, s2)])
    return (
        x.dtype == BF16
        and norm_w.shape == (h,)
        and all(fp8_stream._weight_supported(k, w, s) for k, w, s in weights)
        and supports(n, m, h, n1, n2)
    )


def _row(ref):
    """A 1-D VMEM ref's value as one row."""
    return ref[...].reshape(1, ref.shape[0])


def _kernel(rank_ref, *refs, n, w, eps, rows1, tiles1, rows2, tiles2, prefix):
    gated = tiles2 > 0
    n_in, n_ar = (7 if gated else 5), 7
    x_hbm, res_hbm, nw_hbm, s1_hbm, w1_hbm = refs[:5]
    s2_hbm, w2_hbm = refs[5:7] if gated else (None, None)
    out_hbm, res_out_hbm = refs[n_in : n_in + 2]
    scratch = refs[n_in + 2 :]
    ar, scratch = scratch[:n_ar], scratch[n_ar:]
    total_v, res_v, nw_v, s1_v, o_v, io_sem, xq_v, xs_v, w1buf, sem1, acc1 = scratch[
        :11
    ]
    if gated:
        s2_v, hq_v, hs_v, w2buf, sem2, acc2 = scratch[11:]
    me = rank_ref[0]
    slots1 = w1buf.shape[0]
    tiles = tiles1 + tiles2

    def weight_copy(g):
        if g < tiles1:
            src, buf, sem, slot = (
                w1_hbm.at[pl.ds(g * rows1, rows1), :],
                w1buf,
                sem1,
                g % slots1,
            )
        else:
            j = g - tiles1
            src, buf, sem, slot = (
                w2_hbm.at[pl.ds(j * rows2, rows2), :],
                w2buf,
                sem2,
                j % _NBUF,
            )
        return pltpu.make_async_copy(src, buf.at[slot], sem.at[slot])

    small = [(res_hbm, res_v), (nw_hbm, nw_v), (s1_hbm, s1_v)]
    if gated:
        small.append((s2_hbm, s2_v))
    small = [
        pltpu.make_async_copy(s, d, io_sem.at[i]) for i, (s, d) in enumerate(small)
    ]
    for c in small:
        c.start()
    started = prefix
    for g in range(started):
        weight_copy(g).start()
    sends = sar.finish(me, total_v, ar, sar.start(me, x_hbm, ar, n=n, w=w), n=n, w=w)
    small[0].wait()
    small[1].wait()
    r = (total_v[...].astype(F32) + res_v[...].astype(F32)).astype(BF16)
    res_v[...] = r
    res_copy = pltpu.make_async_copy(res_v, res_out_hbm, io_sem.at[len(small)])
    res_copy.start()
    y = r.astype(F32)
    y = y * jax.lax.rsqrt(jnp.mean(y * y, axis=1, keepdims=True) + eps)
    y = (y * _row(nw_v).astype(F32)).astype(BF16)
    xq_v[...], xs_v[...] = fp8_stream._quantize_rows(y)

    for g in range(started, min(_NBUF, tiles)):
        weight_copy(g).start()
    started = max(started, min(_NBUF, tiles))

    def stream(first, count, rows, lhs, buf, acc):
        nonlocal started
        for j in range(count):
            g = first + j
            weight_copy(g).wait()
            slot = j % (slots1 if g < tiles1 else _NBUF)
            y = jax.lax.dot_general(
                lhs[:, pl.ds(j * rows, rows)],
                buf[slot],
                fp8_stream._NN,
                preferred_element_type=F32,
            )
            if j == 0:
                acc[...] = y
            else:
                acc[...] += y
            # Refill the slot just read; past the prefix keep _NBUF in flight.
            target = min(max(g + _NBUF, min(g + slots1, slots1 + _NBUF - 1)), tiles - 1)
            while started <= target:
                weight_copy(started).start()
                started += 1

    stream(0, tiles1, rows1, xq_v, w1buf, acc1)
    small[2].wait()
    h = (acc1[...] * xs_v[...] * _row(s1_v)).astype(BF16)
    if gated:
        inter = h.shape[1] // 2
        hq_v[...], hs_v[...] = fp8_stream._quantize_rows(
            silu_and_mul_bf16(h[:, :inter], h[:, inter:])
        )
        stream(tiles1, tiles2, rows2, hq_v, w2buf, acc2)
        small[3].wait()
        h = (acc2[...] * hs_v[...] * _row(s2_v)).astype(BF16)
    o_v[...] = h
    out_copy = pltpu.make_async_copy(o_v, out_hbm, io_sem.at[len(small) + 1])
    out_copy.start()
    for c in sends:
        c.wait_send()
    res_copy.wait()
    out_copy.wait()


@functools.cache
def _build(n, m, h, n1, n2, eps, norm_dtype, max_prefix=None):
    rows1, tiles1, rows2, tiles2, prefix, vmem = _plan(m, h, n1, n2, max_prefix)
    w = h // n
    gated = n2 is not None
    nout = n2 if gated else n1
    slots1 = tiles1 if not gated else max(prefix, _NBUF)
    scratch = [
        *sar.scratch_shapes(n, m, w),
        pltpu.VMEM((m, h), BF16),  # all-reduced sum
        pltpu.VMEM((m, h), BF16),  # residual
        pltpu.VMEM((h,), norm_dtype),  # norm weight
        pltpu.VMEM((n1,), F32),  # first weight's scale
        pltpu.VMEM((m, nout), BF16),  # out
        pltpu.SemaphoreType.DMA((6,)),
        pltpu.VMEM((m, h), FP8),  # quantized normed rows
        pltpu.VMEM((m, 1), F32),
        pltpu.VMEM((slots1, rows1, n1), FP8),  # first weight's prefix + ring
        pltpu.SemaphoreType.DMA((slots1,)),
        pltpu.VMEM((m, n1), F32),
    ]
    if gated:
        inter = n1 // 2
        scratch += [
            pltpu.VMEM((n2,), F32),  # down scale
            pltpu.VMEM((m, inter), FP8),  # quantized activation
            pltpu.VMEM((m, 1), F32),
            pltpu.VMEM((_NBUF, rows2, n2), FP8),  # down ring
            pltpu.SemaphoreType.DMA((_NBUF,)),
            pltpu.VMEM((m, n2), F32),
        ]
    any_space = pl.BlockSpec(memory_space=pl.ANY)
    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    # The residual crosses attention: kept in HBM, XLA adds no copy around it.
    in_specs = [any_space] + [hbm] * (6 if gated else 4)
    kind = f"gated_mlp_i{n1 // 2}_n{n2}_p{prefix}" if gated else f"matmul_n{n1}"
    return pl.pallas_call(
        functools.partial(
            _kernel,
            n=n,
            w=w,
            eps=eps,
            rows1=rows1,
            tiles1=tiles1,
            rows2=rows2,
            tiles2=tiles2,
            prefix=prefix,
        ),
        out_shape=(
            jax.ShapeDtypeStruct((m, nout), BF16),
            pltpu.MemorySpace.HBM((m, h), BF16),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=in_specs,
            out_specs=(any_space, hbm),
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem, collective_id=sar.COLLECTIVE_ID
        ),
        name=f"all_reduce_fp8_stream_{kind}-m_{m}-h_{h}-n_{n}",
    )


def all_reduce_norm_linear(
    x, residual, norm_w, rank, w1, s1, w2=None, s2=None, *, n, eps, max_prefix=None
):
    """Per-rank body (inside shard_map over the n ranks of the all-reduce):
    with t = x summed over the ranks, returns (linear(rms_norm(residual + t)),
    residual + t), with the RMSNorm weight norm_w [h] and linear the
    per-channel FP8 matmul by w1 [h, n1] or, given w2, down(SiluAndMul(gate_up))
    with w1 the merged gate|up weight and w2 [n1 / 2, n2] the down weight.
    Operands must pass `supports`."""
    if not _operands_supported(n, x, norm_w, w1, s1, w2, s2):
        raise ValueError(
            f"all_reduce_fp8_stream does not take x {x.shape} {x.dtype}, "
            f"w1 {w1.shape} {w1.dtype}, w2 {None if w2 is None else w2.shape}"
        )
    m, h = x.shape
    tr = sar.tile_rows()
    mp = -(-m // tr) * tr
    if mp != m:
        pad = ((0, mp - m), (0, 0))
        x, residual = jnp.pad(x, pad), jnp.pad(residual, pad)
    # Every weight and parameter stays in HBM in its stored shape, where the
    # kernel copies it from: XLA would otherwise stage or relayout it with
    # ops around the call.
    pin = functools.partial(
        pltpu.with_memory_space_constraint, memory_space=pltpu.MemorySpace.HBM
    )
    weights = [pin(s1.astype(F32)), pin(w1)]
    n2 = None
    if w2 is not None:
        n2 = w2.shape[1]
        weights += [pin(s2.astype(F32)), pin(w2)]
    call = _build(n, mp, h, w1.shape[1], n2, float(eps), norm_w.dtype, max_prefix)
    out, res = call(
        rank.reshape((1,)).astype(jnp.int32),
        x,
        pin(residual),
        pin(norm_w),
        *weights,
    )
    return (out, res) if mp == m else (out[:m], res[:m])
