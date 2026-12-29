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
"""Residual add + RMSNorm (and optionally the next linear's dynamic per-row FP8
quantization) in one VMEM-resident Pallas pass for decode-sized steps.

For ``x``, ``residual`` ``[T, H]`` bf16 and ``weight`` ``[H]`` the float32
multiplier: ``s = bf16(x + residual)``, ``y = bf16(s * rsqrt(mean(s**2) + eps)
* weight)``, the rounding points of the ``tpu`` IR provider
(layers/adapter/ir_ops.py ``fused_add_rms_norm``). Returns ``(y, s)``.

XLA runs it as a sum-of-squares fusion and a normalize fusion per norm (and
folds the normalize into every consumer that reads it, recomputing it there);
at a 16-64 row decode step each fusion is a fixed cost several times its data.
The Pallas call reads and writes VMEM only. ``s`` is bit-identical to XLA's.
``y`` differs from XLA's in the last bf16 bit on about a quarter of the
elements on tpu7x: the sums of squares differ, and the kernel's is the more
accurate (worst-row error against a float64 oracle 3.7e-3, at the bf16
rounding floor, vs 6.5e-3 for XLA's, at 16 and 64 rows x 2048).
"""

import functools

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp

from vllm_torchtpu.kernels.quantized_matmul import row_quant
from vllm_torchtpu.kernels.quantized_matmul.util import quantize_tensor


def reference(x, residual, weight, eps):
    """The XLA path, as the ``tpu`` IR provider computes it."""
    s = (x.astype(jnp.float32) + residual.astype(jnp.float32)).astype(x.dtype)
    sf = s.astype(jnp.float32)
    var = jnp.mean(jnp.square(sf), axis=-1, keepdims=True)
    y = sf * jax.lax.rsqrt(var + eps) * weight.astype(jnp.float32)
    return y.astype(x.dtype), s


def supports(rows: int, hidden: int, max_rows: int) -> bool:
    """Whether a ``[rows, hidden]`` step takes the Pallas call."""
    return rows <= max_rows and row_quant.supports(rows, hidden)


def _kernel(x_ref, r_ref, w_ref, *refs, eps, block, write_y):
    if write_y:
        y_ref, s_ref, *quant_refs = refs
    else:
        # The normed rows only feed the quantization: a VMEM scratch.
        s_ref, *quant_refs, y_ref = refs
    rows, hidden = x_ref.shape
    chunks = row_quant.lane_chunks(hidden, block)
    for r0 in range(0, rows, block):
        rs = pl.ds(r0, block)
        acc = None
        for cs in chunks:
            s = x_ref[rs, cs].astype(jnp.float32) + r_ref[rs, cs].astype(jnp.float32)
            s = s.astype(s_ref.dtype)
            s_ref[rs, cs] = s
            sf = s.astype(jnp.float32)
            acc = sf * sf if acc is None else acc + sf * sf
        var = jnp.sum(acc, axis=1, keepdims=True) / hidden
        inv = jax.lax.rsqrt(var + eps)
        for cs in chunks:
            y = s_ref[rs, cs].astype(jnp.float32) * inv * w_ref[:, cs]
            y_ref[rs, cs] = y.astype(y_ref.dtype)
        if quant_refs:
            # Quantizes the bf16 normed rows, as the unfused FP8 linear does.
            row_quant.quantize_rows_in_kernel(y_ref, rs, chunks, *quant_refs)


def _pallas_add_rms_norm(x, residual, weight, eps, quant_dtype, interpret, write_y):
    rows, hidden = x.shape
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    rows_shape = jax.ShapeDtypeStruct((rows, hidden), x.dtype)
    out_shape = [rows_shape] * (2 if write_y else 1)
    quant = quant_dtype is not None
    if quant:
        out_shape += [
            jax.ShapeDtypeStruct((rows, hidden), quant_dtype),
            jax.ShapeDtypeStruct((1, rows), jnp.float32),
        ]
    outs = pl.pallas_call(
        functools.partial(
            _kernel,
            eps=float(eps),
            block=row_quant.row_block(rows),
            write_y=write_y,
        ),
        out_shape=out_shape,
        in_specs=[vmem] * 3,
        out_specs=[vmem] * len(out_shape),
        scratch_shapes=[] if write_y else [pltpu.VMEM((rows, hidden), x.dtype)],
        name="fused_add_rmsnorm" if quant_dtype is None else "fused_add_rmsnorm_fp8",
        # The operands are XLA's VMEM buffers; the scoped limit covers the
        # kernel's intermediates (at most 1.6x the input's bytes on tpu7x at
        # 16-128 rows). Mosaic's default reserves 32 MiB for the whole call,
        # which keeps XLA from prefetching weights across it.
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=max(1 << 20, 4 * x.size * x.dtype.itemsize)
        ),
        interpret=interpret,
    )(x, residual, weight.reshape(1, hidden).astype(jnp.float32))
    if not quant:
        return tuple(outs)
    *ys, q, scale = outs
    return *ys, q, scale.reshape(rows, 1)


def _check_operands(x, residual, weight):
    if residual.shape != x.shape or weight.shape != (x.shape[1],):
        raise ValueError(
            f"fused_add_rms_norm expects residual {x.shape} and weight "
            f"({x.shape[1]},), got {residual.shape} and {weight.shape}"
        )
    return x.dtype == residual.dtype == jnp.bfloat16


def fused_add_rms_norm(
    x: jax.Array,
    residual: jax.Array,
    weight: jax.Array,
    eps: float,
    *,
    max_rows: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """``(normed, new_residual)``; bf16 steps of at most ``max_rows`` rows that
    `supports` admits run the Pallas call, others the same math in XLA.
    ``interpret`` runs the Pallas call in interpret mode (CPU tests)."""
    rows, hidden = x.shape
    bf16 = _check_operands(x, residual, weight)
    if not (bf16 and supports(rows, hidden, max_rows)):
        return reference(x, residual, weight, eps)
    return _pallas_add_rms_norm(x, residual, weight, eps, None, interpret, True)


def fused_add_rms_norm_fp8(
    x: jax.Array,
    residual: jax.Array,
    weight: jax.Array,
    eps: float,
    quant_dtype: jnp.dtype,
    *,
    max_rows: int,
    write_y: bool = True,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    """`fused_add_rms_norm` plus the normed rows quantized per row with
    `quantize_tensor`: ``(normed, new_residual, q [T, H], scale [T, 1] f32)``,
    without ``normed`` when not ``write_y`` (a result nobody reads still costs
    the call its write to HBM). Other steps run `reference` and
    `quantize_tensor` in XLA."""
    rows, hidden = x.shape
    bf16 = _check_operands(x, residual, weight)
    if not (bf16 and supports(rows, hidden, max_rows)):
        y, s = reference(x, residual, weight, eps)
        ys = (y, s) if write_y else (s,)
        return *ys, *quantize_tensor(y, quant_dtype)
    return _pallas_add_rms_norm(
        x, residual, weight, eps, quant_dtype, interpret, write_y
    )
