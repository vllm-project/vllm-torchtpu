# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""The one-core MoE layer's shared expert up to its down projection in one
Pallas call: the fp8 gate/up projection of the norm's fp8 rows, SiLU(gate) *
up, and the per-row fp8 quant of that intermediate that ``combine_shared_down``
takes.

Without it these are three XLA fusions on the TensorCore: the gate/up matmul
writes bf16 ``[T, 2 * I]`` to HBM, the activation reads it back and writes the
bf16 intermediate plus its row maxima, and the quant reads that again. Here a
row block's gate and up columns come out of the MXU chunk by chunk, the
activation runs on them in VMEM and only the fp8 rows and their scales leave.
The whole gate/up weight stays in VMEM while the row blocks stream past it; it
arrives chunk by chunk under the first block's dots, and each block's quant
pass runs under the next block's dots (grid step i projects block i and
quantizes block i - 1).

Bit for bit the XLA chain it replaces (``xla_prequantized_matmul``, the
runner's ``SiluAndMul``, ``quantize_tensor``) as the served program computes
it: each chunk is one whole-K fp8 dot to f32, scaled by the row and then the
column scale and rounded to bf16; SiLU in f32 as ``x / (1 + exp(-x))``,
rounded to bf16, times up, rounded to bf16 again (torch_tpu compiles the served
graph without XLA's excess precision, so both roundings the graph writes
happen); the row max of the bf16 magnitudes,
``scale = f32(amax) * f32(1 / 448)`` (0 -> 1), and
``clip(f32(mid) / scale)`` to fp8 (tests/kernels/test_moe_shared_gate_up.py
checks it on a v7x).
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_LANES = 128
# Rows per grid step and intermediate columns per dot pair; 512 x 512 measured
# as fast as any of 256-1024 rows and 256-1024 columns on a v7x.
TILE_ROWS = 512
CHUNK = 512


def silu_and_mul(gate: jax.Array, up: jax.Array) -> jax.Array:
    """The runner's ``SiluAndMul`` on bf16 halves, as its graph writes it. A
    jit with excess precision allowed (JAX's default on TPU) drops the inner
    rounding; the served program keeps it (``_silu_and_mul_rounded``)."""
    g = gate.astype(jnp.float32)
    return (g / (1.0 + jnp.exp(-g))).astype(jnp.bfloat16) * up


def _silu_and_mul_rounded(gate: jax.Array, up: jax.Array) -> jax.Array:
    """``silu_and_mul`` with both of its bf16 roundings: the SiLU, then the
    product (exact in f32 for two bf16 factors, so rounding it once is the
    bf16 multiply)."""
    g = gate.astype(jnp.float32)
    silu = (g / (1.0 + jnp.exp(-g))).astype(jnp.bfloat16)
    return (silu.astype(jnp.float32) * up.astype(jnp.float32)).astype(jnp.bfloat16)


def _vmem_bytes(tile_rows: int, hidden: int, inter: int) -> int:
    """Double-buffered rows and outputs, the single-buffered weight and its
    scales, two blocks of the bf16 intermediate and (lane-padded) scales and
    one chunk's f32 gate and up products."""
    return (
        2 * tile_rows * hidden
        + hidden * 2 * inter
        + 2 * inter * 4
        + 2 * (tile_rows * inter + tile_rows * _LANES * 4)
        + 2 * (tile_rows * inter * 2 + tile_rows * _LANES * 4)
        + 2 * tile_rows * CHUNK * 4
    )


def unsupported_reason(
    tokens: int, hidden: int, inter: int, *, interpret: bool = False
) -> str | None:
    """None if the kernel takes these shapes, else the reason (interpret mode
    has no VMEM to fit)."""
    if tokens % TILE_ROWS:
        return f"tokens {tokens} is not a multiple of the {TILE_ROWS}-row tile"
    if inter % CHUNK or hidden % _LANES:
        return (
            f"intermediate {inter} / hidden {hidden} do not split in {CHUNK} / {_LANES}"
        )
    if interpret:
        return None
    need = _vmem_bytes(TILE_ROWS, hidden, inter)
    vmem = pltpu.get_tpu_info().vmem_capacity_bytes * 7 // 8
    if need > vmem:
        return f"needs {need} bytes of VMEM, over {vmem}"
    return None


def _kernel(
    x_ref,
    w_hbm,
    xs_ref,
    ws_ref,
    q_ref,
    s_ref,
    w_ref,
    mid_buf,
    scale_buf,
    sems,
    *,
    blocks: int,
    q_max: float,
):
    step = pl.program_id(0)
    inter = q_ref.shape[1]
    chunks = inter // CHUNK

    def weight_copy(c, half):
        cols = pl.ds(half * inter + c * CHUNK, CHUNK)
        return pltpu.make_async_copy(
            w_hbm.at[:, cols], w_ref.at[:, cols], sems.at[2 * c + half]
        )

    def body(new, old, first):
        """Project the row block into slot ``new`` and quantize slot ``old``
        (either may be None), one column chunk of each at a time; ``first``
        waits for each weight chunk before its dot."""
        if new is not None:
            x = x_ref[...]
            xs = xs_ref[...]
            peak = None
        if old is not None:
            scale_old = scale_buf[old]
        for c in range(chunks):
            cols = slice(c * CHUNK, (c + 1) * CHUNK)
            if new is not None:
                halves = []
                for half in (0, 1):
                    w_cols = slice(
                        half * inter + c * CHUNK, half * inter + (c + 1) * CHUNK
                    )
                    if first:
                        weight_copy(c, half).wait()
                    acc = jnp.dot(
                        x, w_ref[:, w_cols], preferred_element_type=jnp.float32
                    )
                    halves.append((acc * xs * ws_ref[:, w_cols]).astype(jnp.bfloat16))
                mid = _silu_and_mul_rounded(*halves)
                mid_buf[new, :, cols] = mid
                mag = jnp.abs(mid).astype(jnp.float32)
                peak = mag if peak is None else jnp.maximum(peak, mag)
            if old is not None:
                y = mid_buf[old, :, cols].astype(jnp.float32) / scale_old
                q_ref[:, cols] = jnp.clip(y, -q_max, q_max).astype(q_ref.dtype)
        if new is not None:
            scale = jnp.max(peak, axis=-1, keepdims=True) * jnp.float32(1.0 / q_max)
            scale_buf[new] = jnp.where(scale == 0, jnp.float32(1.0), scale)
        if old is not None:
            s_ref[...] = scale_old

    @pl.when(step == 0)
    def _():
        for c in range(chunks):
            for half in (0, 1):
                weight_copy(c, half).start()
        body(0, None, first=True)

    if blocks > 1:

        @pl.when((step > 0) & (step < blocks))
        def _():
            body(step % 2, (step - 1) % 2, first=False)

    @pl.when(step == blocks)
    def _():
        body(None, (blocks - 1) % 2, first=False)


def _whole(i):
    return (0, 0)


def shared_gate_up_quant(
    x_q: jax.Array,
    x_scale: jax.Array,
    w13: jax.Array,
    w13_scale: jax.Array,
    *,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """x_q fp8 [T, H], x_scale f32 [T, 1], w13 fp8 [H, 2I] (gate columns, then
    up), w13_scale f32 [2I] -> (mid_q fp8 [T, I], mid_scale f32 [T, 1]), the
    ``quantize_tensor(silu_and_mul(xla_prequantized_matmul(...)))`` pair."""
    tokens, hidden = x_q.shape
    inter = w13.shape[1] // 2
    reason = unsupported_reason(tokens, hidden, inter, interpret=interpret)
    if reason is not None:
        raise ValueError(f"shared_gate_up_quant: {reason}")
    q_dtype = w13.dtype
    blocks = tokens // TILE_ROWS
    vmem = None if interpret else pltpu.get_tpu_info().vmem_capacity_bytes * 7 // 8

    def rows(i):
        return (jnp.minimum(i, blocks - 1), 0)

    def out_rows(i):
        return (jnp.maximum(i - 1, 0), 0)

    return pl.pallas_call(
        functools.partial(_kernel, blocks=blocks, q_max=float(jnp.finfo(q_dtype).max)),
        grid=(blocks + 1,),
        in_specs=[
            pl.BlockSpec((TILE_ROWS, hidden), rows),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec((TILE_ROWS, 1), rows),
            pl.BlockSpec((1, 2 * inter), _whole, pipeline_mode=pl.Buffered(1)),
        ],
        out_specs=[
            pl.BlockSpec((TILE_ROWS, inter), out_rows),
            pl.BlockSpec((TILE_ROWS, 1), out_rows),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tokens, inter), q_dtype),
            jax.ShapeDtypeStruct((tokens, 1), jnp.float32),
        ],
        scratch_shapes=[
            pltpu.VMEM((hidden, 2 * inter), q_dtype),
            pltpu.VMEM((2, TILE_ROWS, inter), jnp.bfloat16),
            pltpu.VMEM((2, TILE_ROWS, 1), jnp.float32),
            pltpu.SemaphoreType.DMA((2 * (inter // CHUNK),)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=vmem
        ),
        interpret=interpret,
        name=f"moe_shared_gate_up_quant_t{tokens}_h{hidden}_i{inter}",
    )(x_q, w13, x_scale, w13_scale.reshape(1, 2 * inter).astype(jnp.float32))
