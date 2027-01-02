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
At T=2048 it takes the expert dispatch's FP8 rows instead of quantizing x
again; given those rows it is bitwise equal to the unfused path.
"""

import functools
from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import (
    SHARED_EXPERT_TUNING,
    get_tpu_version,
)
from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul

_FP8_MAX = 448.0
_LANES = 128

# x as the expert dispatch sends it, rowquant_fp8's rows: FP8 chunks
# [rows, k / 128, 128], and the f32 row scales [tokens, 1] of all of them.
WireRows = tuple[Sequence[jax.Array], jax.Array]


def is_supported(
    x: jax.Array,
    w13: jax.Array,
    s13: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
    wire_rows: WireRows | None = None,
) -> bool:
    """Whether concrete lowering inputs match a measured specialization."""
    if x.ndim != 2 or w13.ndim != 2 or w2.ndim != 2:
        return False
    k = x.shape[1]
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
        and (get_tpu_version(), _row_tiles(x, wire_rows), k, inter)
        in SHARED_EXPERT_TUNING
    )


def _row_tiles(x, wire_rows):
    """SHARED_EXPERT_TUNING's tokens: x's rows, or those of each wire chunk."""
    if wire_rows is None:
        return x.shape[0]
    return tuple(chunk.shape[0] for chunk in wire_rows[0])


def _row_scale(maximum):
    s = maximum * jnp.float32(1.0 / _FP8_MAX)
    return jnp.where(s == 0, 1.0, s)


def quantize_rows(x, q, scale, *, rows=32):
    """quantize_tensor's FP8 rows and f32 row scales, bit for bit, from ref x
    into refs q and scale, `rows` at a time."""

    def block(start, size):
        a = x[pl.ds(start, size), :].astype(jnp.float32)
        s = _row_scale(jnp.max(jnp.abs(a), axis=1, keepdims=True))
        q[pl.ds(start, size), :] = jnp.clip(a / s, -_FP8_MAX, _FP8_MAX).astype(q.dtype)
        scale[pl.ds(start, size), :] = s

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
    width,
    down_width,
    depth,
    split,
    quant_rows,
    limit,
):
    inter = w2.shape[0]
    n_up = inter // width
    n_down = w2.shape[1] // down_width
    n_stream = n_up + n_down
    # Every wire chunk is a row tile. The tiles share each weight window, so
    # the weights stream once, and what follows a tile's dots (its epilogue,
    # its rows' quantization) overlaps the next tile's.
    wired = isinstance(x, tuple)
    tiles = len(x[0]) if wired else 1
    rows = q.shape[0] // tiles

    def part(ref, tile):
        return ref if tiles == 1 else ref.at[pl.ds(tile * rows, rows)]

    # One weight stream, gate/up windows then down windows, `depth` deep; each
    # window moves as `split` row-chunk DMAs so more descriptors are in flight.
    def chunks(src, dst, sem):
        size = src.shape[0] // split
        return tuple(
            pltpu.make_async_copy(
                src.at[pl.ds(c * size, size)], dst.at[pl.ds(c * size, size)], sem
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

    def output(j, tile):
        slot = j % 2 * tiles + tile
        return pltpu.make_async_copy(
            ob.at[slot],
            part(out, tile).at[:, pl.ds(j * down_width, down_width)],
            osem.at[slot],
        )

    def row_copies(tile):
        if not wired:
            return (pltpu.make_async_copy(x, xb, xsem),)
        (chunks, scale), (staged, scale_b) = x, xb
        words = chunks[tile].bitcast(jnp.uint32).reshape(staged.shape[1:])
        copies = (pltpu.make_async_copy(words, staged.at[tile], xsem.at[tile]),)
        if tile == 0:
            copies += (pltpu.make_async_copy(scale, scale_b, xsem.at[0]),)
        return copies

    def quantized_rows(tile):
        """Fill a tile's rows of q and xs."""
        if not wired:
            quantize_rows(xb, q, xs, rows=quant_rows)
            return
        # Imported here because fused_moe imports this module.
        from vllm_torchtpu.kernels.fused_moe.v2.kernel import _relayout_staged_rows

        staged, scale_b = xb
        _relayout_staged_rows(
            staged.at[tile], q.bitcast(jnp.uint32), 0, tile * rows // 4, rows
        )
        lanes = scale_b[pl.ds(tile * rows // _LANES, rows // _LANES), :]
        part(xs, tile)[...] = lanes.reshape(rows, 1)

    scales = (
        pltpu.make_async_copy(s13, s13b, ssem.at[0]),
        pltpu.make_async_copy(s2, s2b, ssem.at[1]),
    )
    with jax.named_scope("se_input_issue"):
        for tile in range(tiles):
            for c in row_copies(tile):
                c.start()
        for i in range(depth):
            start(i)
        for c in scales:
            c.start()
    with jax.named_scope("se_input_wait"):
        for c in row_copies(0):
            c.wait()
    with jax.named_scope("se_quant_x"):
        quantized_rows(0)
    for c in scales:
        c.wait()

    def dot(a, b):
        return jax.lax.dot_general(
            a, b, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

    # Software-pipelined: a step's matmuls (one window, one tile) are issued
    # before the last step's epilogue, in one basic block, so the scheduler
    # overlaps MXU and VPU work. The raw f32 products park in VMEM between the
    # two (exact).
    def gate_up_dots(step):
        i, tile = divmod(step, tiles)
        if tile == 0:
            wait(i)
        zb[step % 2, 0] = dot(part(q, tile)[...], gb[i % depth])
        zb[step % 2, 1] = dot(part(q, tile)[...], ub[i % depth])
        if tile == tiles - 1:
            start(i + depth)

    def gate_up_epilogue(step):
        i, tile = divmod(step, tiles)
        zs = [
            (
                (zb[step % 2, c] * part(xs, tile)[...])
                * s13b[pl.ds(col, width)][None, :]
            ).astype(out.dtype)
            for c, col in enumerate((i * width, inter + i * width))
        ]
        a = silu_and_mul_with_clamp(zs[0], zs[1], limit)
        part(h, tile)[:, pl.ds(i * width, width)] = a
        m = jnp.max(jnp.abs(a.astype(jnp.float32)), axis=1, keepdims=True)
        top = part(hmax, tile)
        top[...] = m if i == 0 else jnp.maximum(top[...], m)

    def quantize_h(tile):
        s = _row_scale(part(hmax, tile)[...])
        part(hs, tile)[...] = s
        part(hq, tile)[...] = jnp.clip(
            part(h, tile)[...].astype(jnp.float32) / s, -_FP8_MAX, _FP8_MAX
        ).astype(hq.dtype)

    def down_dot(step):
        j, tile = divmod(step, tiles)
        if tile == 0:
            wait(n_up + j)
            # Every wait drains the MXU, so the tiles' output waits join the
            # window's: in the epilogue, as one tile has them, they cost 5 us.
            if tiles > 1 and j >= 2:
                for c in range(tiles):
                    output(j - 2, c).wait()
        zd[step % 2] = dot(part(hq, tile)[...], w2b[j % depth])
        if tile == tiles - 1:
            start(n_up + j + depth)

    def down_epilogue(step):
        j, tile = divmod(step, tiles)
        if tiles == 1 and j >= 2:
            output(j - 2, tile).wait()
        z = (zd[step % 2] * part(hs, tile)[...]) * s2b[
            pl.ds(j * down_width, down_width)
        ][None, :]
        ob[j % 2 * tiles + tile] = z.astype(out.dtype)
        output(j, tile).start()

    up_steps, down_steps = n_up * tiles, n_down * tiles
    with jax.named_scope("se_gate_up"):
        gate_up_dots(0)
        for tile in range(1, tiles):
            for c in row_copies(tile):
                c.wait()
            quantized_rows(tile)
        for step in range(up_steps):
            if step + 1 < up_steps:
                gate_up_dots(step + 1)
            elif tiles > 1:
                down_dot(0)  # its tile's rows are quantized already
            gate_up_epilogue(step)
            if tiles > 1 and step >= up_steps - tiles:
                quantize_h(step % tiles)

    if tiles == 1:
        with jax.named_scope("se_quant_h"):
            quantize_h(0)

    with jax.named_scope("se_down"):
        if tiles == 1:
            down_dot(0)
        for step in range(down_steps):
            if step + 1 < down_steps:
                down_dot(step + 1)
            down_epilogue(step)

    with jax.named_scope("se_drain"):
        for step in range(max(n_down - 2, 0) * tiles, down_steps):
            output(*divmod(step, tiles)).wait()


def fused_shared_expert(
    x: jax.Array,
    w13: jax.Array,
    s13: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
    *,
    limit: float,
    wire_rows: WireRows | None = None,
    tuning: tuple[int, int, int, int, int, int] | None = None,
) -> jax.Array:
    """``down(silu_and_mul_with_clamp(gate_up(x)))`` for per-channel FP8 weights.

    `w13` is the merged gate/up weight `[k, 2 * inter]` (gate columns first),
    `w2` the down weight `[inter, k]`, both (k, n) with per-output-channel f32
    scales. `wire_rows` are `x` quantized, read in its place. `tuning` =
    (width, down_width, depth, split, quant_rows, vmem_bytes) overrides the
    table (for measurement only).
    """
    if not is_supported(x, w13, s13, w2, s2, wire_rows):
        raise ValueError("Fused shared expert requires qualified v7 inputs")
    t, k = x.shape
    inter = w2.shape[0]
    if tuning is None:
        tuning = SHARED_EXPERT_TUNING[
            (get_tpu_version(), _row_tiles(x, wire_rows), k, inter)
        ]
    width, down_width, depth, split, quant_rows, vmem_budget = tuning
    if inter % width or k % down_width or inter % split or k % split:
        raise ValueError(f"{tuning=} does not tile {inter=} / {k=}")
    # The activations are read with one DMA into VMEM, which works from
    # either memory, so they are taken wherever XLA left them: forcing them
    # to HBM cost a 2.9 MB copy before every call at DP16 C768 (~2.1 us).
    w13, s13, w2, s2 = (
        pltpu.with_memory_space_constraint(a, pltpu.HBM) for a in (w13, s13, w2, s2)
    )
    rows, tiles, activations = t, 1, x
    x_buffer, x_sem = pltpu.VMEM((t, k), x.dtype), pltpu.SemaphoreType.DMA
    if wire_rows is not None:
        chunks, scale = wire_rows
        rows, tiles = chunks[0].shape[0], len(chunks)
        activations = (tuple(chunks), scale.reshape(t // _LANES, _LANES))
        x_buffer = (
            pltpu.VMEM((tiles, rows * k // (4 * _LANES), _LANES), jnp.uint32),
            pltpu.VMEM((t // _LANES, _LANES), jnp.float32),
        )
        x_sem = pltpu.SemaphoreType.DMA((tiles,))
    return pl.pallas_call(
        functools.partial(
            _kernel,
            width=width,
            down_width=down_width,
            depth=depth,
            split=split,
            quant_rows=quant_rows,
            limit=limit,
        ),
        out_shape=jax.ShapeDtypeStruct((t, k), x.dtype),
        in_specs=(
            jax.tree.map(lambda _: pl.BlockSpec(memory_space=pl.ANY), activations),
        )
        + (pl.BlockSpec(memory_space=pltpu.HBM),) * 4,
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=(
            x_buffer,  # xb
            pltpu.VMEM((t, k), w13.dtype),  # q
            pltpu.VMEM((t, 1), jnp.float32),  # xs
            pltpu.VMEM((t, inter), x.dtype),  # h
            pltpu.VMEM((t, 1), jnp.float32),  # hmax
            pltpu.VMEM((t, inter), w2.dtype),  # hq
            pltpu.VMEM((t, 1), jnp.float32),  # hs
            pltpu.VMEM((depth, k, width), w13.dtype),  # gb
            pltpu.VMEM((depth, k, width), w13.dtype),  # ub
            pltpu.VMEM((2 * inter,), jnp.float32),  # s13b
            pltpu.VMEM((depth, inter, down_width), w2.dtype),  # w2b
            pltpu.VMEM((k,), jnp.float32),  # s2b
            pltpu.VMEM((2 * tiles, rows, down_width), x.dtype),  # ob
            pltpu.VMEM((2, 2, rows, width), jnp.float32),  # zb
            pltpu.VMEM((2, rows, down_width), jnp.float32),  # zd
            x_sem,
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((depth,)),
            pltpu.SemaphoreType.DMA((depth,)),
            pltpu.SemaphoreType.DMA((depth,)),
            pltpu.SemaphoreType.DMA((2 * tiles,)),
        ),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem_budget),
        # Without a cost the scheduler treats the call as free and placed it
        # after the routed expert kernel (DP16 C768, ledger ag5xm86g-53),
        # where nothing overlaps it, instead of under the SparseCore pre-push
        # the XLA gate/up matmul it replaces used to cover.
        cost_estimate=pl.CostEstimate(
            flops=2 * t * (k * 2 * inter + inter * k),
            transcendentals=t * inter,
            bytes_accessed=(
                w13.size * w13.dtype.itemsize
                + w2.size * w2.dtype.itemsize
                + 2 * t * k * x.dtype.itemsize
                + 4 * (s13.size + s2.size)
            ),
        ),
        name="fused_shared_expert_fp8",
    )(activations, w13, s13, w2, s2)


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


# The staged form (``staged_shared_expert``): the kernel that ran before (the push
# MoE's routing exchange, whose HBM is otherwise idle) left the rows quantized and
# most of the weights in VMEM, so the call is bound by the MXUs. Up to
# STAGED_MAX_ROWS rows a core. The window widths set the dots' tiling: these
# reproduce XLA's bits.
STAGED_MAX_ROWS = 128
STAGED_WIDTH = 768
STAGED_DOWN_WIDTH = 2560
_STAGED_ROW_CHUNKS = 4  # DMAs a down window moves as
# The call holds 18 MB. XLA keeps both halves in VMEM up to this kernel for a
# limit of 25 to 30 MiB; below and above it evicts one and reads it back.
_STAGED_VMEM_BYTES = 28 << 20


def is_staged_supported(
    x: jax.Array, w13: jax.Array, s13: jax.Array, w2: jax.Array, s2: jax.Array
) -> bool:
    """Whether ``staged_shared_expert`` takes these per-core operands."""
    if x.ndim != 2 or w13.ndim != 2 or w2.ndim != 2:
        return False
    tokens, k = x.shape
    inter = w2.shape[0]
    return (
        0 < tokens <= STAGED_MAX_ROWS
        and w13.shape == (k, 2 * inter)
        and w2.shape[1] == k
        and inter % STAGED_WIDTH == inter % _STAGED_ROW_CHUNKS == 0
        and k % STAGED_DOWN_WIDTH == 0
        and s13.shape == (2 * inter,)
        and s2.shape == (k,)
        and x.dtype == jnp.bfloat16
        and w13.dtype == w2.dtype == jnp.float8_e4m3fn
        and s13.dtype == s2.dtype == jnp.float32
    )


def _staged_kernel(
    q,  # [T, k] fp8
    xs,  # [T, 1] f32
    gate,  # [k, inter] fp8
    up,  # [k, inter] fp8
    s13,  # [2 * inter] f32
    w2,  # HBM [inter, k] fp8
    s2,  # [k] f32
    out,  # HBM [T, k] bf16
    zb,  # [2, 2, T, width] f32: gate and up dots of two windows
    h,  # [T, inter] bf16
    hmax,  # [T, 1] f32
    hq,  # [T, inter] fp8
    hs,  # [T, 1] f32
    zd,  # [2, T, down_width] f32
    ob,  # [2, T, down_width] bf16
    w2b,  # [inter, k] fp8
    wsem,  # DMA [down windows]
    osem,  # DMA [2]
    *,
    limit,
):
    inter = w2.shape[0]
    width, down_width = zb.shape[3], zd.shape[2]
    n_up, n_down = inter // width, w2.shape[1] // down_width

    def dot(a, b):
        return jax.lax.dot_general(
            a, b, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

    def down_copies(j):
        rows = inter // _STAGED_ROW_CHUNKS
        for c in range(_STAGED_ROW_CHUNKS):
            at = (pl.ds(c * rows, rows), pl.ds(j * down_width, down_width))
            yield pltpu.make_async_copy(w2.at[at], w2b.at[at], wsem.at[j])

    def output(j):
        return pltpu.make_async_copy(
            ob.at[j % 2], out.at[:, pl.ds(j * down_width, down_width)], osem.at[j % 2]
        )

    # Software-pipelined as `_kernel` is: window i + 1's dots are issued before
    # window i's epilogue.
    def gate_up_dots(i):
        for c, w in enumerate((gate, up)):
            zb[i % 2, c] = dot(q[...], w[:, pl.ds(i * width, width)])

    def gate_up_epilogue(i):
        zs = [
            ((zb[i % 2, c] * xs[...]) * s13[pl.ds(col, width)][None, :]).astype(h.dtype)
            for c, col in enumerate((i * width, inter + i * width))
        ]
        a = silu_and_mul_with_clamp(zs[0], zs[1], limit)
        h[:, pl.ds(i * width, width)] = a
        m = jnp.max(jnp.abs(a.astype(jnp.float32)), axis=1, keepdims=True)
        hmax[...] = m if i == 0 else jnp.maximum(hmax[...], m)

    def down_dot(j):
        for c in down_copies(j):
            c.wait()
        zd[j % 2] = dot(hq[...], w2b[:, pl.ds(j * down_width, down_width)])

    def down_epilogue(j):
        if j >= 2:
            output(j - 2).wait()
        z = (zd[j % 2] * hs[...]) * s2[pl.ds(j * down_width, down_width)][None, :]
        ob[j % 2] = z.astype(out.dtype)
        output(j).start()

    # A loop, so that the copies start in a basic block of their own: started in
    # the dots' block, the call takes 9.9 us instead of 6.8 (v7, T128).
    @pl.loop(0, n_down, unroll=False)
    def _(j):
        for c in down_copies(j):
            c.start()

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
    with jax.named_scope("se_down"):
        down_dot(0)
        for j in range(n_down):
            if j + 1 < n_down:
                down_dot(j + 1)
            down_epilogue(j)
        for j in range(max(n_down - 2, 0), n_down):
            output(j).wait()


def staged_shared_expert(
    q: jax.Array,
    scale: jax.Array,
    gate: jax.Array,
    up: jax.Array,
    s13: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
    *,
    limit: float,
) -> jax.Array:
    """``fp8_swiglu_mlp``, bit for bit, with quantize_rows' `q` and `scale`,
    w13's halves `gate` and `up` already in VMEM (is_staged_supported). w2
    streams in under their dots: XLA reserves 32 MiB of VMEM for each of its own
    ops between the two kernels, and all three weights do not fit beside it."""
    t = q.shape[0]
    inter, k = w2.shape
    f32, bf16, fp8 = jnp.float32, jnp.bfloat16, w2.dtype
    vmem, dma = pltpu.VMEM, pltpu.SemaphoreType.DMA
    scratch = (
        vmem((2, 2, t, STAGED_WIDTH), f32),  # zb
        vmem((t, inter), bf16),  # h
        vmem((t, 1), f32),  # hmax
        vmem((t, inter), fp8),  # hq
        vmem((t, 1), f32),  # hs
        vmem((2, t, STAGED_DOWN_WIDTH), f32),  # zd
        vmem((2, t, STAGED_DOWN_WIDTH), bf16),  # ob
        vmem((inter, k), fp8),  # w2b
    )
    in_vmem = pl.BlockSpec(memory_space=vmem)
    in_hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        functools.partial(_staged_kernel, limit=limit),
        out_shape=pltpu.HBM((t, k), bf16),
        in_specs=(in_vmem,) * 5 + (in_hbm, in_vmem),
        out_specs=in_hbm,
        scratch_shapes=scratch + (dma((k // STAGED_DOWN_WIDTH,)), dma((2,))),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_STAGED_VMEM_BYTES),
        # Not free to the scheduler (see fused_shared_expert).
        cost_estimate=pl.CostEstimate(
            flops=2 * t * 3 * k * inter,
            transcendentals=t * inter,
            bytes_accessed=w2.size + 2 * t * k,
        ),
        name=f"staged_shared_expert_t{t}",
    )(q, scale, gate, up, s13, pltpu.with_memory_space_constraint(w2, pltpu.HBM), s2)


# Chip-pair split of the gate_up projection (``fp8_swiglu_gate_up_pair``): the
# two TensorCores of a chip each multiply both cores' rows by half of w13's
# columns, so each streams half of it. Rows per core: multiples of 16 up to
# PAIR_MAX_ROWS; at 256 the exchanged rows cost more than the halved weight
# stream saves. Half h's rows land at row h * S of an FP8 scratch,
# S = _pair_stride(rows).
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
# Barrier semaphore id; distinct from the MoE kernels' (0-2), the paired
# output projection's (3) and the paired Q-B projection's (4).
PAIR_COLLECTIVE_ID = 5


def is_pair_supported(
    x: jax.Array, w13: jax.Array, s13: jax.Array, w2: jax.Array, s2: jax.Array
) -> bool:
    """Whether ``fp8_swiglu_gate_up_pair`` takes these per-core inputs."""
    if x.ndim != 2 or w13.ndim != 2 or w2.ndim != 2:
        return False
    tokens, k = x.shape
    inter = w2.shape[0]
    return (
        tokens % _PAIR_ROW_TILE == 0
        and 0 < tokens <= PAIR_MAX_ROWS
        and w13.shape == (k, 2 * inter)
        and inter % PAIR_WIDTH == 0
        and k % (PAIR_K_SPLIT * _FP8_ROW_TILE) == 0
        and s13.shape == (2 * inter,)
        and x.dtype == jnp.bfloat16
        and w13.dtype == jnp.float8_e4m3fn
        and s13.dtype == jnp.float32
    )


def _pair_stride(tokens):
    """Rows between the two halves' rows in the FP8 scratch: an FP8 row-tile
    multiple, so the second half's slice starts on a tile, except at 16 rows
    (one half-tile each, as the 16-row build always ran)."""
    if tokens == _PAIR_ROW_TILE:
        return tokens
    return -(-tokens // _FP8_ROW_TILE) * _FP8_ROW_TILE


def _matmul_pair_kernel(
    rank,  # SMEM [1] i32: this core's mesh index
    x,  # [T, k] bf16: this core's rows
    w,  # HBM [k, n] fp8
    s,  # HBM [n] f32
    out,  # HBM [T, n] bf16: this core's rows
    xb,  # [T, k] bf16
    q,  # [T, k] fp8: this core's quantized rows
    xs,  # [T, 1] f32: their row scales
    qb,  # [2S, k] fp8: half h's rows at rows h * S (S = _pair_stride(T))
    xsb,  # [2S, 1] f32
    wb,  # [depth, k, width] fp8
    sb,  # [n / 2] f32: this half's column scales
    ob,  # [windows, 2S, width] bf16
    rsem,  # DMA [2]: local row copies
    ssem,  # DMA
    wsem,  # DMA [depth]
    osem,  # DMA
    rrecv,  # DMA [2]: the mate's rows
    orecv,  # DMA: the mate's columns of this core's rows
    send,  # DMA: every copy to the mate
    xsem,  # DMA: the rows' copy in
    *,
    pairs,
    priority,
    k_split,
):
    tokens = q.shape[0]
    stride = qb.shape[0] // 2
    half_n = sb.shape[0]
    depth, width = wb.shape[0], wb.shape[2]
    windows = half_n // width
    # Scalar selects over the static table: a table operand would be one
    # more scalar prefetch, waited before the body (and the weight stream).
    me = rank[0]
    mate, half = (jnp.int32(v) for v in pairs[0])
    for r, (m, h) in enumerate(pairs[1:], 1):
        mate = jnp.where(me == r, jnp.int32(m), mate)
        half = jnp.where(me == r, jnp.int32(h), half)
    peer = dict(device_id=(mate,), device_id_type=pl.DeviceIdType.MESH)
    # Rows between the halves (stride > tokens) are never written: the dot's
    # rows are independent and those rows' results are never copied out.
    mine = pl.multiple_of(half * stride, _PAIR_ROW_TILE)
    theirs = pl.multiple_of(stride - mine, _PAIR_ROW_TILE)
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
        s_copy.start()
        x_copy.wait()
        # quantize_tensor's rows, bit for bit (as fused_shared_expert's).
        quantize_rows(xb, q, xs, rows=min(tokens, _FP8_ROW_TILE))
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
    with jax.named_scope("se_pair_drain"):
        for i in range(windows):
            out_copy(i).wait()
            out_send(i).wait_recv()
        for c in row_sends:
            c.wait_send()
        for i in range(windows):
            out_send(i).wait_send()


def _quantized_matmul_pair(x, w, s, rank, pairs):
    """``xla_quantized_matmul(x, w, s)`` of this core's rows, bit for bit:
    each core quantizes its rows, then multiplies both cores' rows by half of
    the columns and sends the mate its rows of them."""
    tokens, k = x.shape
    n = w.shape[1]
    rows = 2 * _pair_stride(tokens)
    half_n = n // 2
    width, depth = PAIR_WIDTH, min(PAIR_DEPTH, half_n // PAIR_WIDTH)
    windows = half_n // width
    hbm = pltpu.HBM
    w, s = (pltpu.with_memory_space_constraint(a, hbm) for a in (w, s))
    dma = pltpu.SemaphoreType.DMA
    return pl.pallas_call(
        functools.partial(
            _matmul_pair_kernel,
            pairs=pairs,
            priority=PAIR_WEIGHT_PRIORITY,
            k_split=PAIR_K_SPLIT,
        ),
        out_shape=jax.ShapeDtypeStruct((tokens, n), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec(memory_space=hbm),
                pl.BlockSpec(memory_space=hbm),
            ],
            out_specs=pl.BlockSpec(memory_space=hbm),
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
            ),
            grid=(),
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=PAIR_COLLECTIVE_ID,
            vmem_limit_bytes=32 * 1024 * 1024,
            disable_semaphore_checks=True,
        ),
        name="fp8_matmul_pair",
    )(jnp.asarray(rank, jnp.int32).reshape(1), x, w, s)


def fp8_swiglu_gate_up_pair(
    x: jax.Array,
    w13: jax.Array,
    s13: jax.Array,
    rank: jax.Array,
    *,
    pairs: tuple[tuple[int, int], ...],
    limit: float,
) -> jax.Array:
    """``fp8_swiglu_gate_up``, bit for bit, with the projection split between
    this core and its chip-mate, which runs the same call on its own rows:
    each multiplies both cores' rows by half of w13's columns. ``rank`` is
    this core's mesh index (a scalar) and ``pairs[r]`` = (mesh index r's
    mate, r's half); call inside ``shard_map`` over that mesh axis
    (is_pair_supported)."""
    gate, up = jnp.split(
        _quantized_matmul_pair(x, w13, s13, rank, tuple(pairs)), 2, axis=-1
    )
    return silu_and_mul_with_clamp(gate, up, limit)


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
