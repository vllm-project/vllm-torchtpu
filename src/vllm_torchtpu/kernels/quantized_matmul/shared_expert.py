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

"""Per-channel FP8 SwiGLU MLP (gate/up, clamped SiLU-and-mul, down) as one kernel.

Computes what the XLA path computes op for op: ``xla_quantized_matmul`` for
both projections (full-row FP32 activation quantization, f32 accumulation,
row scale then column scale, bf16 output) and ``SiluAndMulWithClamp`` as torch
lowers it (bf16 clamps, f32 ``1 / (1 + exp(-x))`` rounded to bf16, bf16
products). Both weights stream through VMEM in column windows; the
intermediate never leaves VMEM. The output is bitwise equal to the unfused
path at the decode shape (T=288); at the prefill buckets (T=512, 1024) the
GEMMs accumulate in another order, so it agrees within FP8 quantization noise.
"""

import functools
from collections.abc import Callable, Iterator
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.collectives.util import chip_mate
from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import (
    SHARED_EXPERT_TUNING,
    get_tpu_version,
)
from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul

_FP8_MAX = 448.0
# A kernel that asks for more scoped VMEM than this issues its local
# HBM -> HBM DMAs on a ~30x slower, blocking path (v7x, 6144 5 KB row copies:
# 37 us at <= 48 MiB, 970 us at >= 50 MiB, whatever VMEM the kernel uses).
_LOCAL_COPY_VMEM_LIMIT = 48 * 1024**2


def is_supported(
    x: jax.Array,
    w13: jax.Array,
    s13: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
) -> bool:
    """Whether concrete lowering inputs match a measured specialization."""
    if x.ndim != 2 or w13.ndim != 2 or w2.ndim != 2:
        return False
    t, k = x.shape
    inter = w2.shape[0]
    return (
        w13.shape == (k, 2 * inter)
        and w2.shape[1] == k
        and s13.shape == (2 * inter,)
        and s2.shape == (k,)
        and x.dtype == jnp.bfloat16
        and w13.dtype == jnp.float8_e4m3fn
        and w2.dtype == jnp.float8_e4m3fn
        and s13.dtype == jnp.float32
        and s2.dtype == jnp.float32
        and (get_tpu_version(), t, k, inter) in SHARED_EXPERT_TUNING
    )


def _row_scale(maximum):
    s = maximum * jnp.float32(1.0 / _FP8_MAX)
    return jnp.where(s == 0, 1.0, s)


def quantize_row_scale(maximum):
    """The activation row scale of quantize_rows from a row's max |x| (f32)."""
    return _row_scale(maximum)


def quantize_with_scale(x, scale):
    """Elements of x quantized against their row's quantize_row_scale."""
    return jnp.clip(x.astype(jnp.float32) / scale, -_FP8_MAX, _FP8_MAX).astype(
        jnp.float8_e4m3fn
    )


def quantize_rows(x):
    """x's rows as the fused kernel quantizes its activations: (FP8 rows, f32
    row scales). Row-wise, so any block of rows quantizes the same."""
    s = quantize_row_scale(
        jnp.max(jnp.abs(x.astype(jnp.float32)), axis=1, keepdims=True)
    )
    return quantize_with_scale(x, s), s


def _quantize_rows(x, q, scale, *, rows):
    def block(start, size):
        q[pl.ds(start, size), :], scale[pl.ds(start, size), :] = quantize_rows(
            x[pl.ds(start, size), :]
        )

    @pl.loop(0, x.shape[0] // rows, unroll=False)
    def body(i):
        block(i * rows, rows)

    if x.shape[0] % rows:
        block(x.shape[0] // rows * rows, x.shape[0] % rows)


def silu_and_mul_with_clamp(gate, up, limit):
    """vLLM's SiluAndMulWithClamp (alpha 1, beta 0) in torch's lowered op order."""
    gate = jnp.minimum(gate, jnp.asarray(limit, gate.dtype))
    up = jnp.clip(up, jnp.asarray(-limit, up.dtype), jnp.asarray(limit, up.dtype))
    sig = 1.0 / (jnp.exp(-gate.astype(jnp.float32)) + 1.0)
    return (gate * sig.astype(gate.dtype)) * up


def _kernel(
    *refs,
    width,
    down_width,
    depth,
    split,
    quant_rows,
    limit,
    n_copies=0,
    scatter_rows=False,
    prequantized=False,
    gate_up_only=False,
):
    if n_copies:
        # The row copies' table rides scalar prefetch, their source and
        # destination after the weights and the output.
        idx_sm, *refs = refs
    # The activations: bf16 rows, or (prequantized) their FP8 rows and scales.
    n_x = 2 if prequantized else 1
    x, refs = tuple(refs[:n_x]), refs[n_x:]
    if n_copies:
        rows_hbm, *refs = refs
    # gate_up_only: (w13, s13) in, the quantized intermediate (hq, hs) out.
    n_w, n_out = (2, 2) if gate_up_only else (4, 1)
    weights, outs, refs = refs[:n_w], refs[n_w : n_w + n_out], refs[n_w + n_out :]
    if n_copies:
        rows_out, *scratch, rsem = refs
        copies = (idx_sm, rows_hbm, rows_out, rsem)
    else:
        scratch, copies = refs, None
    if prequantized:
        scratch = [None, *scratch]  # no bf16 staging buffer
    body = _gate_up_kernel if gate_up_only else _mlp
    body(
        x, *weights, *outs, *scratch,
        copies=copies, n_copies=n_copies, scatter_rows=scatter_rows,
        width=width, down_width=down_width, depth=depth, split=split,
        quant_rows=quant_rows, limit=limit,
    )  # fmt: skip


def _weight_stream(
    *,
    width,
    down_width,
    depth,
    split,
    w13=None,
    gb=None,
    ub=None,
    gsem=None,
    usem=None,
    w2=None,
    w2b=None,
    w2sem=None,
):
    """One weight stream, gate/up windows (where `w13` is given) then down
    windows (where `w2` is), `depth` deep; each window moves as `split`
    row-chunk DMAs so more descriptors are in flight. Returns (n_up, n_down,
    start, wait) over the stream's window index."""
    inter = 0 if w13 is None else w13.shape[1] // 2
    n_up = 0 if w13 is None else inter // width
    n_down = 0 if w2 is None else w2.shape[1] // down_width
    n_stream = n_up + n_down

    def chunks(src, dst, sem):
        rows = src.shape[0] // split
        return tuple(
            pltpu.make_async_copy(
                src.at[pl.ds(c * rows, rows)], dst.at[pl.ds(c * rows, rows)], sem
            )
            for c in range(split)
        )

    def stream(i):
        if i < n_up:
            slot = i % depth
            return chunks(
                w13.at[:, pl.ds(i * width, width)], gb.at[slot], gsem.at[slot]
            ) + chunks(
                w13.at[:, pl.ds(inter + i * width, width)], ub.at[slot], usem.at[slot]
            )
        j = i - n_up
        slot = j % depth
        return chunks(
            w2.at[:, pl.ds(j * down_width, down_width)], w2b.at[slot], w2sem.at[slot]
        )

    def start(i):
        if i < n_stream:
            for c in stream(i):
                c.start()

    def wait(i):
        for c in stream(i):
            c.wait()

    return n_up, n_down, start, wait


def _copy_batches(copies, n_copies, n_up, scatter_rows):
    """The row copies, issued one batch per gate/up window beside that
    window's matmuls: their descriptor issue takes the scalar slots the
    MXU-bound windows leave free. A down window is half as long and does
    not hide a batch's issue."""
    batch = -(-n_copies // n_up)
    issued = [0]

    def copy_batch():
        lo, issued[0] = issued[0], min(n_copies, issued[0] + batch)
        if copies is None:
            return
        idx_sm, rows_hbm, rows_out, rsem = copies
        for j in range(lo, issued[0]):
            if scatter_rows:
                src, dst = idx_sm[j] >> 16, idx_sm[j] & 0xFFFF
            else:
                src, dst = idx_sm[j], j
            pltpu.make_async_copy(
                rows_hbm.at[pl.ds(src, 1)], rows_out.at[pl.ds(dst, 1)], rsem
            ).start()

    return copy_batch


def _wait_copies(copies):
    if copies is not None:
        # DMA semaphores count bytes: one wait the size of the whole
        # destination retires every row copy.
        rows_out = copies[2]
        pltpu.make_async_copy(rows_out, rows_out, copies[3]).wait()


def _dot(a, b):
    return jax.lax.dot_general(
        a, b, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )


def _land_inputs(x, xb, q, xs, xsem, scales, start, *, depth, quant_rows):
    """Start the scales, the activations and the first `depth` windows; wait
    the activations (quantizing bf16 ones) and the scales."""
    # x is (bf16 rows,) staged in xb and quantized here, or (FP8 rows, row
    # scales) quantized ahead of the call, which land in q and xs directly.
    inputs = tuple(
        pltpu.make_async_copy(src, dst, xsem)
        for src, dst in zip(x, (xb,) if xb is not None else (q, xs))
    )
    # The scales go first: issued behind the weight windows they landed
    # ~2.3 us after quantized rows did (T1024), a wait in front of the dots.
    with jax.named_scope("se_input_issue"):
        for c in scales:
            c.start()
        for c in inputs:
            c.start()
        for i in range(depth):
            start(i)
    with jax.named_scope("se_input_wait"):
        for c in inputs:
            c.wait()
    if xb is not None:
        with jax.named_scope("se_quant_x"):
            _quantize_rows(xb, q, xs, rows=quant_rows)
    for c in scales:
        c.wait()


def _gate_up(
    q, xs, h, hmax, hq, hs, gb, ub, s13b, zb, *, start, wait, n_up, depth, width,
    limit, copy_batch,
):  # fmt: skip
    """The gate/up windows, the clamped SiLU-and-mul and the intermediate's
    row quantization into (hq, hs)."""
    inter = n_up * width

    # Software-pipelined: window i + 1's matmuls are issued before window i's
    # epilogue, in one basic block, so the scheduler overlaps MXU and VPU work.
    # The raw f32 products park in VMEM between the two (exact).
    def gate_up_dots(i):
        copy_batch()
        wait(i)
        zb[i % 2, 0] = _dot(q[...], gb[i % depth])
        zb[i % 2, 1] = _dot(q[...], ub[i % depth])
        start(i + depth)

    def gate_up_epilogue(i):
        zs = [
            ((zb[i % 2, c] * xs[...]) * s13b[pl.ds(col, width)][None, :]).astype(
                h.dtype
            )
            for c, col in enumerate((i * width, inter + i * width))
        ]
        a = silu_and_mul_with_clamp(zs[0], zs[1], limit)
        h[:, pl.ds(i * width, width)] = a
        m = jnp.max(jnp.abs(a.astype(jnp.float32)), axis=1, keepdims=True)
        hmax[...] = m if i == 0 else jnp.maximum(hmax[...], m)

    with jax.named_scope("se_gate_up"):
        gate_up_dots(0)
        for i in range(n_up):
            if i + 1 < n_up:
                gate_up_dots(i + 1)
            gate_up_epilogue(i)

    with jax.named_scope("se_quant_h"):
        s = _row_scale(hmax[...])
        hs[...] = s
        hq[...] = jnp.clip(h[...].astype(jnp.float32) / s, -_FP8_MAX, _FP8_MAX).astype(
            hq.dtype
        )


def _down(
    hq, hs, w2b, s2b, ob, zd, out, osem, *, start, wait, n_up, n_down, depth,
    copies=None,
):  # fmt: skip
    """The down windows of the quantized intermediate into `out` (HBM), the
    last output copies (and the row `copies`) waited."""
    down_width = w2b.shape[-1]

    def output(j):
        return pltpu.make_async_copy(
            ob.at[j % 2], out.at[:, pl.ds(j * down_width, down_width)], osem.at[j % 2]
        )

    def down_dot(j):
        wait(n_up + j)
        zd[j % 2] = _dot(hq[...], w2b[j % depth])
        start(n_up + j + depth)

    def down_epilogue(j):
        if j >= 2:
            output(j - 2).wait()
        z = (zd[j % 2] * hs[...]) * s2b[pl.ds(j * down_width, down_width)][None, :]
        ob[j % 2] = z.astype(out.dtype)
        output(j).start()

    with jax.named_scope("se_down"):
        down_dot(0)
        for j in range(n_down):
            if j + 1 < n_down:
                down_dot(j + 1)
            down_epilogue(j)

    with jax.named_scope("se_drain"):
        for j in range(max(n_down - 2, 0), n_down):
            output(j).wait()
        _wait_copies(copies)


def _mlp(
    x,
    w13,
    s13,
    w2,
    s2,
    out,
    xb,
    q,
    xs,
    h,
    hmax,
    hq,
    hs,
    gb,
    ub,
    s13b,
    w2b,
    s2b,
    ob,
    zb,
    zd,
    xsem,
    ssem,
    gsem,
    usem,
    w2sem,
    osem,
    *,
    copies,
    n_copies,
    scatter_rows,
    width,
    down_width,
    depth,
    split,
    quant_rows,
    limit,
):
    n_up, n_down, start, wait = _weight_stream(
        width=width, down_width=down_width, depth=depth, split=split,
        w13=w13, gb=gb, ub=ub, gsem=gsem, usem=usem, w2=w2, w2b=w2b, w2sem=w2sem,
    )  # fmt: skip
    scales = (
        pltpu.make_async_copy(s13, s13b, ssem.at[0]),
        pltpu.make_async_copy(s2, s2b, ssem.at[1]),
    )
    _land_inputs(x, xb, q, xs, xsem, scales, start, depth=depth, quant_rows=quant_rows)
    _gate_up(
        q, xs, h, hmax, hq, hs, gb, ub, s13b, zb, start=start, wait=wait,
        n_up=n_up, depth=depth, width=width, limit=limit,
        copy_batch=_copy_batches(copies, n_copies, n_up, scatter_rows),
    )  # fmt: skip
    _down(
        hq, hs, w2b, s2b, ob, zd, out, osem,
        start=start, wait=wait, n_up=n_up, n_down=n_down, depth=depth,
        copies=copies,
    )  # fmt: skip


def _gate_up_kernel(
    x,
    w13,
    s13,
    hq_out,
    hs_out,
    xb,
    q,
    xs,
    h,
    hmax,
    hq,
    hs,
    gb,
    ub,
    s13b,
    zb,
    xsem,
    ssem,
    gsem,
    usem,
    osem,
    *,
    copies,
    n_copies,
    scatter_rows,
    width,
    down_width,
    depth,
    split,
    quant_rows,
    limit,
):
    """_mlp's first half: the quantized intermediate (hq, hs) out to HBM,
    where a later kernel's shared_down runs the down projection."""
    del down_width
    n_up, _, start, wait = _weight_stream(
        width=width, down_width=None, depth=depth, split=split,
        w13=w13, gb=gb, ub=ub, gsem=gsem, usem=usem,
    )  # fmt: skip
    scales = (pltpu.make_async_copy(s13, s13b, ssem.at[0]),)
    _land_inputs(x, xb, q, xs, xsem, scales, start, depth=depth, quant_rows=quant_rows)
    _gate_up(
        q, xs, h, hmax, hq, hs, gb, ub, s13b, zb, start=start, wait=wait,
        n_up=n_up, depth=depth, width=width, limit=limit,
        copy_batch=_copy_batches(copies, n_copies, n_up, scatter_rows),
    )  # fmt: skip
    with jax.named_scope("se_drain"):
        outs = (
            pltpu.make_async_copy(hq, hq_out, osem.at[0]),
            pltpu.make_async_copy(hs, hs_out, osem.at[1]),
        )
        for c in outs:
            c.start()
        for c in outs:
            c.wait()
        _wait_copies(copies)


def fused_shared_expert(
    x: jax.Array | tuple[jax.Array, jax.Array],
    w13: jax.Array,
    s13: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
    *,
    limit: float,
    tuning: tuple[int, int, int, int, int, int] | None = None,
    rows: jax.Array | None = None,
    row_map: jax.Array | None = None,
    scatter_rows: bool = False,
    gate_up_only: bool = False,
):
    """``down(silu_and_mul_with_clamp(gate_up(x)))`` for per-channel FP8 weights.

    `w13` is the merged gate/up weight `[k, 2 * inter]` (gate columns first),
    `w2` the down weight `[inter, k]`, both (k, n) with per-output-channel f32
    scales. `tuning` = (width, down_width, depth, split, quant_rows,
    vmem_bytes) overrides the table (for measurement only).

    With `rows` and `row_map` [n] i32 the kernel also copies rows, one local
    DMA a row issued between its matmul windows, and returns (out, copied):
    copied[j] = rows[row_map[j]], or with `scatter_rows`
    copied[m & 0xFFFF] = rows[m >> 16] for each m in row_map (the push MoE
    routing exchange's two row-map forms, plan_kernel._issue_row_copies).

    `x` may also be the bf16 activations already quantized by
    `quantize_rows`, as (FP8 rows [t, k], f32 row scales [t, 1]); the kernel
    then reads those instead of quantizing, with the same result.

    `gate_up_only` stops before the down projection and returns, in place of
    `out`, the row-quantized intermediate (FP8 [t, inter], f32 [t, 1]) that
    another kernel finishes with shared_down_start / shared_down_finish
    (`w2`, `s2` are then only checked). Same bits as the whole kernel.
    """
    prequantized = isinstance(x, tuple)
    if prequantized:
        xq, xsc = x
        if (
            xq.ndim != 2
            or xq.dtype != jnp.float8_e4m3fn
            or xsc.shape != (xq.shape[0], 1)
            or xsc.dtype != jnp.float32
        ):
            raise ValueError("quantized activations are quantize_rows' (rows, scales)")
        # The rows are read from HBM, where the quantizing kernel writes them:
        # left to XLA, they were prefetched into VMEM and the routed rows
        # evicted. The scales are read wherever they are.
        x_args = (pltpu.with_memory_space_constraint(xq, pltpu.HBM), xsc)
        x = jax.ShapeDtypeStruct(xq.shape, jnp.bfloat16)  # what was quantized
    else:
        x_args = (x,)
    if not is_supported(x, w13, s13, w2, s2):
        raise ValueError("Fused shared expert requires qualified v7 inputs")
    t, k = x.shape
    inter = w2.shape[0]
    if tuning is None:
        tuning = SHARED_EXPERT_TUNING[(get_tpu_version(), t, k, inter)]
    width, down_width, depth, split, quant_rows, vmem_budget = tuning
    if inter % width or k % down_width or inter % split or k % split:
        raise ValueError(f"{tuning=} does not tile {inter=} / {k=}")
    # The activations are read with one DMA into VMEM, which works from
    # either memory, so they are taken wherever XLA left them: forcing them
    # to HBM cost a 2.9 MB copy before every call at DP16 C768 (~2.1 us).
    w13, s13, w2, s2 = (
        pltpu.with_memory_space_constraint(a, pltpu.HBM) for a in (w13, s13, w2, s2)
    )
    if (rows is None) != (row_map is None):
        raise ValueError("rows and row_map are given together or neither is")
    n_copies = 0 if row_map is None else int(row_map.shape[0])
    kernel = functools.partial(
        _kernel,
        width=width,
        down_width=down_width,
        depth=depth,
        split=split,
        quant_rows=quant_rows,
        limit=limit,
        n_copies=n_copies,
        scatter_rows=scatter_rows,
        prequantized=prequantized,
        gate_up_only=gate_up_only,
    )
    scratch_shapes = (() if prequantized else (pltpu.VMEM((t, k), x.dtype),)) + (  # xb
        pltpu.VMEM((t, k), w13.dtype),  # q
        pltpu.VMEM((t, 1), jnp.float32),  # xs
        pltpu.VMEM((t, inter), x.dtype),  # h
        pltpu.VMEM((t, 1), jnp.float32),  # hmax
        pltpu.VMEM((t, inter), w2.dtype),  # hq
        pltpu.VMEM((t, 1), jnp.float32),  # hs
        pltpu.VMEM((depth, k, width), w13.dtype),  # gb
        pltpu.VMEM((depth, k, width), w13.dtype),  # ub
        pltpu.VMEM((2 * inter,), jnp.float32),  # s13b
    )
    if gate_up_only:
        scratch_shapes += (
            pltpu.VMEM((2, 2, t, width), jnp.float32),  # zb
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((depth,)),
            pltpu.SemaphoreType.DMA((depth,)),
            pltpu.SemaphoreType.DMA((2,)),
        )
        weights = (w13, s13)
        # Pinned to HBM, where the expert kernel reads them: an output left
        # to XLA lands in VMEM and evicts the routed rows to make room.
        out_shape = (
            pltpu.HBM((t, inter), w2.dtype),
            pltpu.HBM((t, 1), jnp.float32),
        )
    else:
        scratch_shapes += (
            pltpu.VMEM((depth, inter, down_width), w2.dtype),  # w2b
            pltpu.VMEM((k,), jnp.float32),  # s2b
            pltpu.VMEM((2, t, down_width), x.dtype),  # ob
            pltpu.VMEM((2, 2, t, width), jnp.float32),  # zb
            pltpu.VMEM((2, t, down_width), jnp.float32),  # zd
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((depth,)),
            pltpu.SemaphoreType.DMA((depth,)),
            pltpu.SemaphoreType.DMA((depth,)),
            pltpu.SemaphoreType.DMA((2,)),
        )
        weights = (w13, s13, w2, s2)
        out_shape = (jax.ShapeDtypeStruct((t, k), x.dtype),)
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    name = (
        "fused_shared_expert_fp8"
        + ("_gate_up" if gate_up_only else "")
        + (f"_rows{n_copies}" if n_copies else "")
        + ("_q" if prequantized else "")
    )
    if n_copies:
        # Bounds and semaphore checks would add ~5 ns to each row copy's
        # issue, as the routing exchange's kernel also leaves them out.
        compiler_params = pltpu.CompilerParams(
            vmem_limit_bytes=min(vmem_budget, _LOCAL_COPY_VMEM_LIMIT),
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        )
        *out, copied = pl.pallas_call(
            kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                in_specs=(any_spec,) * (1 + len(x_args)) + (hbm_spec,) * len(weights),
                out_specs=(hbm_spec,) * (len(out_shape) + 1),
                scratch_shapes=scratch_shapes + (pltpu.SemaphoreType.DMA,),
                grid=(),
            ),
            out_shape=out_shape
            + (jax.ShapeDtypeStruct((n_copies, *rows.shape[1:]), rows.dtype),),
            compiler_params=compiler_params,
            cost_estimate=_cost_estimate(x, w13, s13, w2, s2, gate_up_only),
            name=name,
        )(row_map.astype(jnp.int32), *x_args, rows, *weights)
        return (tuple(out) if gate_up_only else out[0]), copied
    out = pl.pallas_call(
        kernel,
        out_shape=out_shape if gate_up_only else out_shape[0],
        in_specs=(any_spec,) * len(x_args) + (hbm_spec,) * len(weights),
        out_specs=(hbm_spec,) * len(out_shape) if gate_up_only else hbm_spec,
        scratch_shapes=scratch_shapes,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem_budget),
        # Without a cost the scheduler treats the call as free and placed it
        # after the routed expert kernel (DP16 C768, ledger ag5xm86g-53),
        # where nothing overlaps it, instead of under the SparseCore pre-push
        # the XLA gate/up matmul it replaces used to cover.
        cost_estimate=_cost_estimate(x, w13, s13, w2, s2, gate_up_only),
        name=name,
    )(*x_args, *weights)
    return tuple(out) if gate_up_only else out


class SharedDown(NamedTuple):
    """shared_down_start's in-flight copies, for shared_down_finish."""

    inputs: tuple
    refs: tuple
    start: Callable
    wait: Callable
    n_down: int
    depth: int


def shared_down_tuning(t, k, inter):
    """(down window, stream depth, DMAs per window) of the fused kernel's
    down projection at this shape, or None where it has no tuning."""
    tuning = SHARED_EXPERT_TUNING.get((get_tpu_version(), t, k, inter))
    return None if tuning is None else tuning[1:4]


def shared_down_buffers(t, k, inter, *, down_width, depth):
    """(shape, dtype) of each VMEM buffer shared_down_scratch allocates."""
    return [
        ((t, inter), jnp.float8_e4m3fn),  # hq
        ((t, 1), jnp.float32),  # hs
        ((depth, inter, down_width), jnp.float8_e4m3fn),  # w2b
        ((k,), jnp.float32),  # s2b
    ]


def shared_down_scratch(t, k, inter, *, down_width, depth):
    """The VMEM buffers and semaphores shared_down_start takes, in order: what
    is in flight between start and finish. The finish's own staging (the
    windows' products and outputs) is scoped to it."""
    buffers = shared_down_buffers(t, k, inter, down_width=down_width, depth=depth)
    return [pltpu.VMEM(shape, dtype) for shape, dtype in buffers] + [
        pltpu.SemaphoreType.DMA,  # inputs
        pltpu.SemaphoreType.DMA((depth,)),  # w2 windows
    ]


def shared_down_start(hq_hbm, hs_hbm, w2_hbm, s2_hbm, scratch, *, depth, split):
    """Inside another kernel: start the down projection's inputs (the
    gate_up_only kernel's (hq, hs), the scales) and its first `depth` weight
    windows into `scratch` (shared_down_scratch's buffers)."""
    hq, hs, w2b, s2b, isem, w2sem = scratch
    n_up, n_down, start, wait = _weight_stream(
        width=None, down_width=w2b.shape[-1], depth=depth, split=split,
        w2=w2_hbm, w2b=w2b, w2sem=w2sem,
    )  # fmt: skip
    assert n_up == 0
    inputs = tuple(
        pltpu.make_async_copy(src, dst, isem)
        for src, dst in ((hq_hbm, hq), (hs_hbm, hs), (s2_hbm, s2b))
    )
    for c in inputs:
        c.start()
    for i in range(depth):
        start(i)
    return SharedDown(inputs, (hq, hs, w2b, s2b), start, wait, n_down, depth)


def shared_down_finish(started, out_hbm):
    """The down projection started by shared_down_start, into `out_hbm`
    [t, k] bf16: the fused kernel's output bits."""
    hq, hs, w2b, s2b = started.refs
    t, down_width = hq.shape[0], w2b.shape[-1]

    def down(ob, zd, osem):
        _down(
            hq, hs, w2b, s2b, ob, zd, out_hbm, osem,
            start=started.start, wait=started.wait, n_up=0, n_down=started.n_down,
            depth=started.depth,
        )  # fmt: skip

    for c in started.inputs:
        c.wait()
    pl.run_scoped(
        down,
        pltpu.VMEM((2, t, down_width), jnp.bfloat16),  # ob
        pltpu.VMEM((2, t, down_width), jnp.float32),  # zd
        pltpu.SemaphoreType.DMA((2,)),
    )


def _cost_estimate(x, w13, s13, w2, s2, gate_up_only=False):
    t, k = x.shape
    inter = w2.shape[0]
    if gate_up_only:
        return pl.CostEstimate(
            flops=2 * t * k * 2 * inter,
            transcendentals=t * inter,
            bytes_accessed=(
                w13.size * w13.dtype.itemsize
                + t * k * x.dtype.itemsize
                + t * inter
                + 4 * s13.size
            ),
        )
    return pl.CostEstimate(
        flops=2 * t * (k * 2 * inter + inter * k),
        transcendentals=t * inter,
        bytes_accessed=(
            w13.size * w13.dtype.itemsize
            + w2.size * w2.dtype.itemsize
            + 2 * t * k * x.dtype.itemsize
            + 4 * (s13.size + s2.size)
        ),
    )


def fp8_swiglu_mlp(
    x: jax.Array,
    w13: jax.Array,
    s13: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
    *,
    limit: float,
) -> jax.Array:
    """``down(silu_and_mul_with_clamp(gate_up(x)))``; one kernel when qualified.

    The token count is concrete only during JAX lowering, so the shape
    dispatch lives here; other shapes run the same ops unfused.
    """
    if is_supported(x, w13, s13, w2, s2):
        return fused_shared_expert(x, w13, s13, w2, s2, limit=limit)
    return fp8_swiglu_down(fp8_swiglu_gate_up(x, w13, s13, limit=limit), w2, s2)


def fp8_swiglu_gate_up(
    x: jax.Array, w13: jax.Array, s13: jax.Array, *, limit: float
) -> jax.Array:
    """The first half of fp8_swiglu_mlp's unfused form: the activated
    gate_up projection, for callers that run work between the halves."""
    gate, up = jnp.split(xla_quantized_matmul(x, w13, s13), 2, axis=-1)
    return silu_and_mul_with_clamp(gate, up, limit)


def fp8_swiglu_down(h: jax.Array, w2: jax.Array, s2: jax.Array) -> jax.Array:
    """The second half of fp8_swiglu_mlp's unfused form."""
    return xla_quantized_matmul(h, w2, s2)


# Chip-pair split of the gate_up projection (``fp8_swiglu_gate_up_pair``): the
# two TensorCores of a chip each multiply both cores' rows by half of w13's
# columns, so each streams half of it. Rows per core: 16, or FP8 row-tile
# multiples up to PAIR_MAX_ROWS (half h's rows land at row h * T of an FP8
# scratch). 128 rows (the CED decoder's prompt-tail window) still gain over
# the unfused XLA gate_up; at 256 the exchanged rows cost more than the
# halved weight stream saves.
PAIR_MAX_ROWS = 128
_PAIR_ROW_TILE = 16
_FP8_ROW_TILE = 32
# The weight stream: every window of a core's 2304 columns issued at entry,
# each as PAIR_K_SPLIT row-chunk DMAs on their own priority, so row and output
# copies never queue behind them (v7, T16, us per call: depth 2 / priority 0
# 8.96, depth 3 / priority 1 7.76, + 4 row chunks 7.57). The window width sets
# the dot's tiling: 768 (and 2304) reproduce XLA's bits, 384 and 1152 do not.
PAIR_WIDTH = 768
PAIR_DEPTH = 3  # windows in flight
PAIR_WEIGHT_PRIORITY = 1
PAIR_K_SPLIT = 4
# The window whose dot the side work (PairSideWork) starts after: the routing
# exchange's rows have landed by then.
PAIR_SIDE_AT = 0
# Barrier semaphore id; distinct from the MoE kernels' (0-2), the paired
# output projection's (3) and the paired Q-B projection's (4).
PAIR_COLLECTIVE_ID = 5
PAIR_VMEM_LIMIT = 32 * 1024 * 1024


def is_pair_supported(
    x: jax.Array, w13: jax.Array, s13: jax.Array, w2: jax.Array, s2: jax.Array
) -> bool:
    """Whether ``fp8_swiglu_gate_up_pair`` takes these per-core inputs."""
    if x.ndim != 2 or w13.ndim != 2 or w2.ndim != 2:
        return False
    tokens, k = x.shape
    inter = w2.shape[0]
    return (
        (tokens == _PAIR_ROW_TILE or tokens % _FP8_ROW_TILE == 0)
        and 0 < tokens <= PAIR_MAX_ROWS
        and w13.shape == (k, 2 * inter)
        and inter % PAIR_WIDTH == 0
        and k % (PAIR_K_SPLIT * _FP8_ROW_TILE) == 0
        and s13.shape == (2 * inter,)
        and x.dtype == jnp.bfloat16
        and w13.dtype == jnp.float8_e4m3fn
        and s13.dtype == jnp.float32
    )


class PairSideWork(NamedTuple):
    """Work another op runs inside the pair kernel while its weight windows
    stream (the kernel's TensorCore mostly waits on them there): its own
    operands, outputs and scratch, and `body(me, operands, outputs, scratch)`,
    a generator: its first part runs after window PAIR_SIDE_AT's dot, each
    `yield` hands the core back to the windows until the next one's dot, and
    what is left after the next to last window's dot runs in the drain.
    `aliases` maps an operand to the output that is the same buffer (indices
    into operands / outputs. `vmem_limit_bytes`, when set, replaces the
    kernel's scoped VMEM limit (for side work whose outputs sit in VMEM, so
    that XLA's staging beside the kernel still fits); `proj_in_vmem` puts the
    projection in VMEM, so its consumers read no HBM while copies the side
    work started may still stream; with `after_windows` one more part runs
    right after the last window's dot, before the drain waits for the output
    copies. With `at_entry` the body's first part runs at the kernel's
    entry, right after its weight windows are issued, and the parts after it
    where a body's first parts run without it."""

    operands: tuple
    in_specs: tuple
    out_shape: tuple
    out_specs: tuple
    scratch: tuple
    aliases: dict
    body: Callable[..., Iterator[None]]
    vmem_limit_bytes: int | None = None
    proj_in_vmem: bool = False
    after_windows: bool = False
    at_entry: bool = False


def _matmul_pair_kernel(rank, *refs, pairs, priority, k_split, side=None, side_at=0):
    """`refs`, in pallas_call order (inputs, outputs, scratch), each group
    followed by the side work's own:
    x [T, k] bf16 (this core's rows, in either memory), w HBM [k, n] fp8,
    s HBM [n] f32; out HBM [T, n] bf16 (this core's rows); xb [T, k] bf16,
    q [T, k] fp8 (this core's quantized rows), xs [T, 1] f32 (their row
    scales), qb [2T, k] fp8 (half h's rows at rows h * T), xsb [2T, 1]
    f32, wb [depth, k, width] fp8, sb [n / 2] f32 (this half's column
    scales), ob [windows, 2T, width] bf16, rsem DMA [2] (local row copies),
    ssem DMA, wsem DMA [depth], osem DMA, rrecv DMA [2] (the mate's rows),
    orecv DMA (the mate's columns of this core's rows), send DMA (every copy
    to the mate), xsem DMA (the rows' copy in). `rank` is SMEM [1] i32, this
    core's mesh index."""
    n_in, n_out = (0, 0) if side is None else (len(side.operands), len(side.out_shape))
    it = iter(refs)
    x, w, s = (next(it) for _ in range(3))
    side_in = [next(it) for _ in range(n_in)]
    out = next(it)
    side_out = [next(it) for _ in range(n_out)]
    xb, q, xs, qb, xsb, wb, sb, ob = (next(it) for _ in range(8))
    rsem, ssem, wsem, osem, rrecv, orecv, send, xsem = (next(it) for _ in range(8))
    side_scratch = list(it)
    tokens = q.shape[0]
    half_n = sb.shape[0]
    depth, width = wb.shape[0], wb.shape[2]
    windows = half_n // width
    # A table operand would be one more scalar prefetch, waited before the
    # body (and the weight stream).
    me = rank[0]
    mate, half = chip_mate(me, pairs)
    peer = dict(device_id=(mate,), device_id_type=pl.DeviceIdType.MESH)
    mine = pl.multiple_of(half * tokens, _PAIR_ROW_TILE)
    theirs = pl.multiple_of(tokens - mine, _PAIR_ROW_TILE)
    col0 = pl.multiple_of(half * half_n, width)

    def stream(i):
        chunk = w.shape[0] // k_split
        return tuple(
            pltpu.make_async_copy(
                w.at[pl.ds(c * chunk, chunk), pl.ds(col0 + i * width, width)],
                wb.at[i % depth, pl.ds(c * chunk, chunk)],
                wsem.at[i % depth],
            )
            for c in range(k_split)
        )

    def start(i):
        for c in stream(i):
            c.start(priority=priority)

    def wait(i):
        for c in stream(i):
            c.wait()

    rows = tuple(zip((q, xs), (qb, xsb)))
    row_copies = tuple(
        pltpu.make_async_copy(src, dst.at[pl.ds(mine, tokens)], rsem.at[r])
        for r, (src, dst) in enumerate(rows)
    )
    row_sends = tuple(
        pltpu.make_async_remote_copy(
            src, dst.at[pl.ds(mine, tokens)], send, rrecv.at[r], **peer
        )
        for r, (src, dst) in enumerate(rows)
    )
    s_copy = pltpu.make_async_copy(s.at[pl.ds(col0, half_n)], sb, ssem)

    def out_cols(i):
        return out.at[:, pl.ds(col0 + i * width, width)]

    def out_copy(i):
        return pltpu.make_async_copy(ob.at[i, pl.ds(mine, tokens)], out_cols(i), osem)

    def out_send(i):
        return pltpu.make_async_remote_copy(
            ob.at[i, pl.ds(theirs, tokens)], out_cols(i), send, orecv, **peer
        )

    side_steps = (
        None if side is None else side.body(me, side_in, side_out, side_scratch)
    )

    def side_step(exhaust=False):
        """Run the side work to its next yield, or to its end."""
        with jax.named_scope("se_pair_side"):
            for _ in side_steps:
                if not exhaust:
                    return

    with jax.named_scope("se_pair_start"):
        # Both cores must be inside this call before either writes to the
        # other's scratch or output; signal first, wait once the local
        # copies are queued.
        barrier = pltpu.get_barrier_semaphore()
        pl.semaphore_signal(barrier, 1, **peer)
        x_copy = pltpu.make_async_copy(x, xb, xsem)
        x_copy.start()
        for i in range(min(depth, windows)):
            start(i)
        if side is not None and side.at_entry:
            side_step()
        s_copy.start()
        x_copy.wait()
        # quantize_tensor's rows, bit for bit (as fused_shared_expert's).
        _quantize_rows(xb, q, xs, rows=min(tokens, _FP8_ROW_TILE))
        for c in row_copies:
            c.start()
        pl.semaphore_wait(barrier, 1)
        for c in row_sends:
            c.start()
        for c in row_copies:
            c.wait()
        for c in row_sends:
            c.wait_recv()  # the mate's rows, same size, same semaphore
        s_copy.wait()
    with jax.named_scope("se_pair_gate_up"):
        for i in range(windows):
            wait(i)
            z = jax.lax.dot_general(
                qb[...],
                wb[i % depth],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            if i + depth < windows:
                start(i + depth)
            # xla_quantized_matmul's epilogue: row scale, then column scale.
            z = (z * xsb[...]) * sb[pl.ds(i * width, width)][None, :]
            ob[i] = z.astype(out.dtype)
            out_copy(i).start()
            out_send(i).start()
            if side is not None and side_at <= i < windows - 1 + side.after_windows:
                side_step()
    with jax.named_scope("se_pair_drain"):
        for i in range(windows):
            out_copy(i).wait()
            out_send(i).wait_recv()
        for c in row_sends:
            c.wait_send()
        for i in range(windows):
            out_send(i).wait_send()
        if side is not None:
            side_step(exhaust=True)


def _quantized_matmul_pair(x, w, s, rank, pairs, side=None):
    """``xla_quantized_matmul(x, w, s)`` of this core's rows, bit for bit:
    each core quantizes its rows, then multiplies both cores' rows by half of
    the columns and sends the mate its rows of them. With `side`
    (PairSideWork) returns (that, the side work's outputs)."""
    tokens, k = x.shape
    n = w.shape[1]
    rows = 2 * tokens
    half_n = n // 2
    width, depth = PAIR_WIDTH, min(PAIR_DEPTH, half_n // PAIR_WIDTH)
    windows = half_n // width
    hbm = pltpu.HBM
    w, s = (pltpu.with_memory_space_constraint(a, hbm) for a in (w, s))
    dma = pltpu.SemaphoreType.DMA
    side_in = () if side is None else tuple(side.in_specs)
    side_out = () if side is None else tuple(side.out_specs)
    proj_space = pltpu.VMEM if side is not None and side.proj_in_vmem else hbm
    res = pl.pallas_call(
        functools.partial(
            _matmul_pair_kernel,
            pairs=pairs,
            priority=PAIR_WEIGHT_PRIORITY,
            k_split=PAIR_K_SPLIT,
            side=side,
            side_at=PAIR_SIDE_AT,
        ),
        out_shape=(
            pltpu.VMEM((tokens, n), x.dtype)
            if proj_space == pltpu.VMEM
            else jax.ShapeDtypeStruct((tokens, n), x.dtype),
        )
        + (() if side is None else tuple(side.out_shape)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec(memory_space=hbm),
                pl.BlockSpec(memory_space=hbm),
                *side_in,
            ],
            out_specs=(pl.BlockSpec(memory_space=proj_space), *side_out),
            scratch_shapes=(
                pltpu.VMEM((tokens, k), x.dtype),  # xb
                pltpu.VMEM((tokens, k), w.dtype),  # q
                pltpu.VMEM((tokens, 1), jnp.float32),  # xs
                pltpu.VMEM((rows, k), w.dtype),  # qb
                pltpu.VMEM((rows, 1), jnp.float32),  # xsb
                pltpu.VMEM((depth, k, width), w.dtype),  # wb
                pltpu.VMEM((half_n,), jnp.float32),  # sb
                pltpu.VMEM((windows, rows, width), x.dtype),  # ob
                dma((2,)),
                dma,
                dma((depth,)),
                dma,
                dma((2,)),
                dma,
                dma,
                dma,
            )
            + (() if side is None else tuple(side.scratch)),
            grid=(),
        ),
        # The side work's aliases, past the scalar prefetch and the 3 operands
        # (inputs) and the projection (outputs).
        input_output_aliases=(
            {} if side is None else {4 + i: 1 + o for i, o in side.aliases.items()}
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=PAIR_COLLECTIVE_ID,
            vmem_limit_bytes=(
                PAIR_VMEM_LIMIT
                if side is None or side.vmem_limit_bytes is None
                else side.vmem_limit_bytes
            ),
            disable_semaphore_checks=True,
        ),
        name="fp8_matmul_pair" + ("" if side is None else "_side"),
    )(
        jnp.asarray(rank, jnp.int32).reshape(1),
        x,
        w,
        s,
        *(() if side is None else side.operands),
    )
    if side is None:
        return res[0]
    return res[0], tuple(res[1:])


def fp8_swiglu_gate_up_pair(
    x: jax.Array,
    w13: jax.Array,
    s13: jax.Array,
    rank: jax.Array,
    *,
    pairs: tuple[tuple[int, int], ...],
    limit: float,
    side: PairSideWork | None = None,
):
    """``fp8_swiglu_gate_up``, bit for bit, with the projection split between
    this core and its chip-mate, which runs the same call on its own rows:
    each multiplies both cores' rows by half of w13's columns. ``rank`` is
    this core's mesh index (a scalar) and ``pairs[r]`` = (mesh index r's
    mate, r's half); call inside ``shard_map`` over that mesh axis
    (is_pair_supported). With ``side`` the kernel also runs that work
    (PairSideWork) and this returns (the projection, its outputs)."""
    res = _quantized_matmul_pair(x, w13, s13, rank, tuple(pairs), side)
    proj, side_out = (res, None) if side is None else res
    gate, up = jnp.split(proj, 2, axis=-1)
    h = silu_and_mul_with_clamp(gate, up, limit)
    return h if side is None else (h, side_out)


# fp8_down_resident's window: 256 to 2560 columns (not 640) reproduce XLA's
# bits at the shared down weight's 2304 rows.
RESIDENT_DOWN_WIDTH = 1280


def resident_down_fits(k, n):
    """Whether fp8_down_resident takes a [k, n] down weight."""
    return k % 128 == 0 and n % RESIDENT_DOWN_WIDTH == 0


def fp8_down_resident(h, buf, sem, s2, *, index):
    """``fp8_swiglu_down(h, w2, s2)``, bit for bit, with w2 already being
    copied into VMEM: as u32 words (four FP8 rows a word, its HBM layout
    bitcast) into the leading rows of ``buf[index]``, landing on the DMA
    semaphore ``sem``. ``buf`` is a VMEM buffer another kernel holds (such
    as the push expert kernel's weight slots), only read here: its holder's
    call must take a value that depends on this one's. Each window's dot
    takes all of w2's rows, as XLA's does; the window (RESIDENT_DOWN_WIDTH)
    sets the bits, checked against XLA's at the served 2304 rows only."""
    width = RESIDENT_DOWN_WIDTH
    tokens, k = h.shape
    n = s2.shape[0]
    words = k // 4
    if (
        not resident_down_fits(k, n)
        or buf.dtype != jnp.uint32
        or buf.shape[1] < words
        or buf.shape[2] < n
    ):
        raise ValueError(f"w2 [{k}, {n}] does not fit buf {buf.shape} {buf.dtype}")

    def kernel(h, buf, sem, s2, out, hq, hs):
        w2 = buf.at[index, pl.ds(0, words), pl.ds(0, n)]
        _quantize_rows(h, hq, hs, rows=min(tokens, _FP8_ROW_TILE))
        pltpu.make_async_copy(w2, w2, sem).wait()
        w2 = w2.bitcast(jnp.float8_e4m3fn)
        for j in range(n // width):
            z = _dot(hq[...], w2[:, pl.ds(j * width, width)])
            # xla_quantized_matmul's epilogue: row scale, then column scale.
            z = (z * hs[...]) * s2[pl.ds(j * width, width)][None, :]
            out[:, pl.ds(j * width, width)] = z.astype(out.dtype)

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    sem_spec = pl.BlockSpec(memory_space=pltpu.SEMAPHORE)
    return pl.pallas_call(
        kernel,
        out_shape=pltpu.VMEM((tokens, n), h.dtype),
        in_specs=[vmem, vmem, sem_spec, vmem],
        out_specs=vmem,
        scratch_shapes=(
            pltpu.VMEM((tokens, k), jnp.float8_e4m3fn),
            pltpu.VMEM((tokens, 1), jnp.float32),
        ),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=4 * 1024 * 1024),
        name="fp8_down_resident",
    )(h, buf, sem, s2)


def fp8_swiglu_mlp_pair(
    x: jax.Array,
    w13: jax.Array,
    s13: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
    rank: jax.Array,
    *,
    pairs: tuple[tuple[int, int], ...],
    limit: float,
) -> jax.Array:
    """``fp8_swiglu_mlp`` with the gate_up projection split with the
    chip-mate (``fp8_swiglu_gate_up_pair``)."""
    return fp8_swiglu_down(
        fp8_swiglu_gate_up_pair(x, w13, s13, rank, pairs=pairs, limit=limit), w2, s2
    )
