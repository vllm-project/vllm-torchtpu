# SPDX-License-Identifier: Apache-2.0
"""The routed rows' FP8 quantization as one pass over the activations.

v2.kernel.rowquant_fp8 lowers to three XLA ops on the prefill buckets: the row
max, the scaled FP8 convert, and a relayout of the rows into the
[rows, hidden // 128, 128] form the routing exchange copies a row at a time.
Each pass reads its input from HBM. This kernel reads every row once and
writes the same scales and rows, bit for bit (the scale math is
v2.kernel._row_scale / _quant_apply)."""

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.fused_moe.v2.host import FP8
from vllm_torchtpu.kernels.fused_moe.v2.host import HIDDEN_LANE_BLOCK as LANES
from vllm_torchtpu.kernels.fused_moe.v2.kernel import _quant_apply, _row_scale
from vllm_torchtpu.kernels.quantized_matmul.shared_expert import (
    quantize_row_scale,
    quantize_with_scale,
)

# Rows quantized together: one FP8 sublane tile of the relayout.
SUB_ROWS = 32
# Rows a grid step reads.
BLOCK_ROWS = 256
# Columns of the shared expert's rows quantized at once: a whole row's f32 values
# would spill (32 x 5120 f32 is 160 vregs).
SHARED_COLS = 512


def rowquant_applies(x) -> bool:
    """Whether rowquant_fp8_rows serves x: bf16 rows in whole grid blocks."""
    t, hidden = x.shape
    return x.dtype == jnp.bfloat16 and t % BLOCK_ROWS == 0 and hidden % LANES == 0


def _kernel(x_ref, q_ref, scale_ref, *shared_refs):
    if shared_refs:
        # The shared expert's rows go to HBM by DMA from a two-slot buffer:
        # left to the pipeline, XLA keeps them in VMEM and evicts something
        # (them or the routed rows) right after the call.
        sq_hbm, ss_ref, sq_vm, sq_sems = shared_refs
        i, n = pl.program_id(0), pl.num_programs(0)
        slot = i % 2

        def sq_copy(step, slot):
            return pltpu.make_async_copy(
                sq_vm.at[slot],
                sq_hbm.at[pl.ds(step * BLOCK_ROWS, BLOCK_ROWS)],
                sq_sems.at[slot],
            )

        @pl.when(i >= 2)
        def _():
            sq_copy(i - 2, slot).wait()

    for r in range(0, BLOCK_ROWS, SUB_ROWS):
        v = x_ref[pl.ds(r, SUB_ROWS), :]
        amax = jnp.max(jnp.abs(v.astype(jnp.float32)), axis=-1, keepdims=True)
        scale, sinv, usable = _row_scale(amax)
        q = _quant_apply(v, sinv.astype(v.dtype), usable)
        blocks = jnp.stack(
            [q[:, c * LANES : (c + 1) * LANES] for c in range(q_ref.shape[1])]
        )
        q_ref[pl.ds(r, SUB_ROWS)] = jnp.swapaxes(blocks, 0, 1)
        scale_ref[pl.ds(r, SUB_ROWS), :] = scale
        if shared_refs:
            # The same row max: shared_expert.quantize_rows' rows and scales.
            shared_scale = quantize_row_scale(amax)
            ss_ref[pl.ds(r, SUB_ROWS), :] = shared_scale
            cols = math.gcd(SHARED_COLS, x_ref.shape[1])
            for c in range(0, x_ref.shape[1], cols):
                sq_vm[slot, pl.ds(r, SUB_ROWS), pl.ds(c, cols)] = quantize_with_scale(
                    x_ref[pl.ds(r, SUB_ROWS), pl.ds(c, cols)], shared_scale
                )
    if shared_refs:
        sq_copy(i, slot).start()

        @pl.when(i == n - 1)
        def _():
            for back in (1, 0):  # the previous step's copy, if any, then this one

                @pl.when(i >= back)
                def _(back=back):
                    sq_copy(i - back, (i - back) % 2).wait()


@functools.cache
def _build(t, hidden, shared):
    scales = pl.BlockSpec((BLOCK_ROWS, 1), lambda i: (i, 0))
    out_specs = (
        pl.BlockSpec((BLOCK_ROWS, hidden // LANES, LANES), lambda i: (i, 0, 0)),
        scales,
    )
    out_shape = (
        jax.ShapeDtypeStruct((t, hidden // LANES, LANES), FP8),
        jax.ShapeDtypeStruct((t, 1), jnp.float32),
    )
    scratch_shapes = ()
    if shared:
        out_specs += (pl.BlockSpec(memory_space=pltpu.HBM), scales)
        out_shape += (
            pltpu.HBM((t, hidden), FP8),
            jax.ShapeDtypeStruct((t, 1), jnp.float32),
        )
        scratch_shapes = (
            pltpu.VMEM((2, BLOCK_ROWS, hidden), FP8),
            pltpu.SemaphoreType.DMA((2,)),
        )
    return pl.pallas_call(
        _kernel,
        grid=(t // BLOCK_ROWS,),
        in_specs=[pl.BlockSpec((BLOCK_ROWS, hidden), lambda i: (i, 0))],
        out_specs=out_specs,
        out_shape=out_shape,
        scratch_shapes=scratch_shapes,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        name=f"moe_push_rowquant_t{t}" + ("_shared" if shared else ""),
    )


def rowquant_fp8_rows(x, shared=False):
    """v2.kernel.rowquant_fp8(x) for rowquant_applies' x, its rows laid out
    [t, hidden // 128, 128]: (rows, scale [t, 1] f32).

    With `shared`, also x quantized for the fused shared expert
    (shared_expert.quantize_rows: FP8 rows [t, hidden] in HBM, scales
    [t, 1]), from the same read of x."""
    if not rowquant_applies(x):
        raise ValueError(f"rowquant_fp8_rows takes bf16 [k * {BLOCK_ROWS}, n * 128]")
    # Pinned to HBM, where the pipelined read overlaps it: left unconstrained,
    # XLA staged all of x into VMEM first, a copy exposed before the call.
    return _build(*x.shape, bool(shared))(
        pltpu.with_memory_space_constraint(x, pltpu.HBM)
    )
