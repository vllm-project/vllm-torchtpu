# SPDX-License-Identifier: Apache-2.0
"""The routed rows' FP8 quantization as one pass over the activations.

v2.kernel.rowquant_fp8 lowers to three XLA ops on the prefill buckets: the row
max, the scaled FP8 convert, and a relayout of the rows into the
[rows, hidden // 128, 128] form the routing exchange copies a row at a time.
Each pass reads its input from HBM. This kernel reads every row once and
writes the same scales and rows, bit for bit (the scale math is
v2.kernel._row_scale / _quant_apply)."""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.fused_moe.v2.host import FP8
from vllm_torchtpu.kernels.fused_moe.v2.host import HIDDEN_LANE_BLOCK as LANES
from vllm_torchtpu.kernels.fused_moe.v2.kernel import _quant_apply, _row_scale

# Rows quantized together: one FP8 sublane tile of the relayout.
SUB_ROWS = 32
# Rows a grid step reads.
BLOCK_ROWS = 256


def rowquant_applies(x) -> bool:
    """Whether rowquant_fp8_rows serves x: bf16 rows in whole grid blocks."""
    t, hidden = x.shape
    return x.dtype == jnp.bfloat16 and t % BLOCK_ROWS == 0 and hidden % LANES == 0


def _kernel(x_ref, q_ref, scale_ref):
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


@functools.cache
def _build(t, hidden):
    return pl.pallas_call(
        _kernel,
        grid=(t // BLOCK_ROWS,),
        in_specs=[pl.BlockSpec((BLOCK_ROWS, hidden), lambda i: (i, 0))],
        out_specs=(
            pl.BlockSpec((BLOCK_ROWS, hidden // LANES, LANES), lambda i: (i, 0, 0)),
            pl.BlockSpec((BLOCK_ROWS, 1), lambda i: (i, 0)),
        ),
        out_shape=(
            jax.ShapeDtypeStruct((t, hidden // LANES, LANES), FP8),
            jax.ShapeDtypeStruct((t, 1), jnp.float32),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        name=f"moe_push_rowquant_t{t}",
    )


def rowquant_fp8_rows(x):
    """v2.kernel.rowquant_fp8(x) for rowquant_applies' x, its rows laid out
    [t, hidden // 128, 128]: (rows, scale [t, 1] f32)."""
    if not rowquant_applies(x):
        raise ValueError(f"rowquant_fp8_rows takes bf16 [k * {BLOCK_ROWS}, n * 128]")
    # Pinned to HBM, where the pipelined read overlaps it: left unconstrained,
    # XLA staged all of x into VMEM first, a copy exposed before the call.
    return _build(*x.shape)(pltpu.with_memory_space_constraint(x, pltpu.HBM))
