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
"""Dynamic per-row FP8 activation quantization as one VMEM-resident Pallas call.

Computes what `util.quantize_tensor(x, fp8)` computes for a `[M, K]` bf16
activation (per-row abs-max, scale, divide, clip, cast) in a single call whose
operands and results stay in VMEM. XLA runs the same math as three fusions
(abs-max reduce, scale select, quantize), each a separate pass with its own
fixed cost, which dominates at decode-sized M.

The arithmetic follows the program XLA compiles for `quantize_block` on TPU:
the division of the abs-max by the dtype max is folded into a multiply by its
float32 reciprocal, so the kernel multiplies by the same constant.
"""

import functools

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
import numpy as np

# Scales leave the kernel as one lane-major [1, M] row, the layout the
# matmul's per-row scale multiply reads: a [M, 1] (or [M, 128]) column costs a
# separate XLA relayout fusion per call.
_LANES = 128
# Rows are processed in blocks of one packed FP8 tile (8 sublanes x 4 rows per
# 32-bit word); a 16-row step is one block of its whole extent.
_FP8_ROW_TILE = 32
_MIN_ROWS = 16
# Elements per f32 working chunk: [16, 1024] or [32, 512] f32 is 16 vregs.
_CHUNK_ELEMS = 16 * 1024
# Every operand stays whole in VMEM: the fused norm holds 9 bytes per element
# (bf16 x, residual, normed, new residual; FP8 rows), 2.25 MiB at this cap.
MAX_ELEMENTS = 256 * 1024


def row_block(rows: int) -> int | None:
    """Rows per block for a `rows`-row step, or None if the kernel cannot take it."""
    if rows == _MIN_ROWS:
        return rows
    if rows > 0 and rows % _FP8_ROW_TILE == 0:
        return _FP8_ROW_TILE
    return None


def lane_chunks(cols: int, block: int) -> list[pl.Slice] | None:
    """Static lane slices covering `cols` for `block`-row blocks, or None if
    `cols` is not lane-aligned."""
    if cols <= 0 or cols % _LANES:
        return None
    chunk = max(_LANES, _CHUNK_ELEMS // block)
    while cols % chunk:
        chunk //= 2
    return [pl.ds(c, chunk) for c in range(0, cols, chunk)]


def supports(rows: int, cols: int) -> bool:
    """Whether the Pallas call takes a `[rows, cols]` activation."""
    block = row_block(rows)
    return (
        rows * cols <= MAX_ELEMENTS
        and block is not None
        and lane_chunks(cols, block) is not None
    )


def quantize_rows_in_kernel(src_ref, rows, chunks, q_ref, s_ref) -> None:
    """Quantizes `src_ref[rows]` per row into `q_ref[rows]` and the scales
    into lanes `rows` of the `[1, M]` row `s_ref`.

    Shared with kernels that produce the rows themselves (fused norms). Matches
    `quantize_block(x, axis=1, target_dtype=q_ref.dtype)` on TPU.
    """
    info = jnp.finfo(q_ref.dtype)
    q_max, q_min = float(info.max), float(info.min)
    inv_q_max = np.float32(1.0) / np.float32(q_max)
    amax = None
    for cs in chunks:
        a = jnp.max(
            jnp.abs(src_ref[rows, cs].astype(jnp.float32)), axis=1, keepdims=True
        )
        amax = a if amax is None else jnp.maximum(amax, a)
    scale = amax * inv_q_max
    scale = jnp.where(scale == 0, jnp.float32(1.0), scale)
    for cs in chunks:
        x = src_ref[rows, cs].astype(jnp.float32)
        q_ref[rows, cs] = jnp.clip(x / scale, q_min, q_max).astype(q_ref.dtype)
    # Column -> row: only the diagonal is non-zero, so the sum is exact.
    n = scale.shape[0]
    sub = jax.lax.broadcasted_iota(jnp.int32, (n, n), 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, (n, n), 1)
    s_ref[:, rows] = jnp.sum(jnp.where(sub == lane, scale, 0.0), axis=0, keepdims=True)


def _kernel(x_ref, q_ref, s_ref, *, block):
    chunks = lane_chunks(x_ref.shape[1], block)
    for r0 in range(0, x_ref.shape[0], block):
        quantize_rows_in_kernel(x_ref, pl.ds(r0, block), chunks, q_ref, s_ref)


def quantize_rows(
    x: jax.Array, quant_dtype: jnp.dtype, *, interpret: bool = False
) -> tuple[jax.Array, jax.Array]:
    """`[M, K]` bf16 -> (`[M, K]` quant_dtype, `[M, 1]` float32 scales).

    `supports(M, K)` must hold; every operand stays in VMEM, so this is for
    decode-sized M only. `interpret` runs the call in interpret mode (CPU tests).
    """
    rows, cols = x.shape
    if not supports(rows, cols):
        raise ValueError(f"quantize_rows does not take a [{rows}, {cols}] activation")
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    q, s = pl.pallas_call(
        functools.partial(_kernel, block=row_block(rows)),
        out_shape=[
            jax.ShapeDtypeStruct((rows, cols), quant_dtype),
            jax.ShapeDtypeStruct((1, rows), jnp.float32),
        ],
        in_specs=[vmem],
        out_specs=[vmem, vmem],
        name="fp8_quantize_rows",
        # The operands are XLA's VMEM buffers; the scoped limit covers the
        # kernel's intermediates (at most 1.6x the input's bytes on tpu7x at
        # 16-128 rows). Mosaic's default reserves 32 MiB for the whole call,
        # which keeps XLA from prefetching weights across it.
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=max(1 << 20, 4 * x.size * x.dtype.itemsize)
        ),
        interpret=interpret,
    )(x)
    return q, s.reshape(rows, 1)
