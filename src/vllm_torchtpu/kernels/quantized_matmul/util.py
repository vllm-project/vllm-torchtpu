# Copyright 2025 Google LLC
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
"""Utility functions for quantized matmul kernel."""

import functools
import os
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax._src import dtypes

from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import TunedValue


def unfold_args(
    conditions: tuple[jax.Array | bool, ...],
    fn_conditions: tuple[bool, ...],
    fn: Callable[..., Any],
):
    """Minimize run-time branching of fn by converting jnp.bool to python bool."""
    if conditions:
        arg = conditions[0]
        if isinstance(arg, bool):
            unfold_args(conditions[1:], fn_conditions + (arg,), fn)
        else:
            assert arg.dtype == jnp.bool and arg.size == 1
            jax.lax.cond(
                arg,
                lambda: unfold_args(conditions[1:], fn_conditions + (True,), fn),
                lambda: unfold_args(conditions[1:], fn_conditions + (False,), fn),
            )
    else:
        fn(*fn_conditions)


def quantize_tensor(
    x: jax.Array, dtype: jnp.dtype, dim: int = -1, block_size: int | None = None
):
    if block_size is not None:
        # Flatten all leading dims into a single batch dim for block
        # quantization, then restore the original shape.
        orig_shape = x.shape
        k_dim = orig_shape[-1]
        x_flat = x.reshape(-1, k_dim)
        n_dim = x_flat.shape[0]
        x_reshaped = x_flat.reshape(n_dim, -1, block_size)
        x_q, scale = quantize_block(x_reshaped, axis=-1, target_dtype=dtype)

        x_q = x_q.reshape(orig_shape)

        return x_q, scale.transpose(1, 2, 0).astype(jnp.float32)
    data_q, scale = quantize_block(x, axis=dim, target_dtype=dtype)
    return data_q, scale.astype(jnp.float32)


# The FP8 dense-linear dot on TPU generations before 7.
#
# Those chips have no native float8_e4m3fn matmul format. With excess
# precision not allowed, which is torch_tpu's default, XLA's e4m3fn x e4m3fn
# dot_general there costs a time proportional to the WEIGHT on every call,
# whatever the row count: 240 us for a [64, 5120] @ [5120, 4608] linear on
# v6e. (Measured; why XLA does it was not traced.) A single-block Mosaic
# kernel doing the same dot takes 23 us and returns the same result bit for
# bit: 45 cases over the three DeepSeek-V4.1 linear shapes, 1 to 384 rows,
# compared on the compiled bf16 output inside torch.compile(backend="tpu").
#
# Generation 7 keeps the XLA dot: its fp8 path is native and already fast.
# VLLM_TPU_FP8_LINEAR_PALLAS_DOT=0 turns the kernel off everywhere.
FP8_PALLAS_DOT_ENV = "VLLM_TPU_FP8_LINEAR_PALLAS_DOT"
# The kernel holds both operands and the f32 result in VMEM at once, so it is
# used only where they fit well inside the limit it is compiled with.
FP8_PALLAS_DOT_VMEM_LIMIT_BYTES = 100 << 20
FP8_PALLAS_DOT_MAX_OPERAND_BYTES = 64 << 20
# Past that bound (the DeepSeek-V4.1 [6144, 25600] projection and the DSpark
# [15360, 5120] one), the same dot runs over a 1-D grid of output-column
# blocks: the whole activation, a [k, block_n] slice of the weight and the
# [m, block_n] f32 result per step, with Pallas double-buffering the weight
# slices so their HBM reads overlap the MXU. The contraction axis is never
# split, so every output element is the same full-k dot the single-block
# kernel computes. block_n is the widest lane multiple dividing n whose weight
# slice is at most FP8_PALLAS_DOT_TILED_MAX_W_BLOCK_BYTES and whose
# double-buffered blocks fit FP8_PALLAS_DOT_TILED_MAX_VMEM_BYTES; shapes with
# no such block_n (very long activations or contraction axes) keep the XLA dot.
FP8_PALLAS_DOT_TILED_MAX_W_BLOCK_BYTES = 8 << 20
FP8_PALLAS_DOT_TILED_MAX_VMEM_BYTES = 48 << 20
# The shapes the kernel has been checked on: rows a whole number of 8 (the
# callers pad to that already) and both feature axes whole lane blocks.
_FP8_PALLAS_DOT_ROW_MULTIPLE = 8
_FP8_PALLAS_DOT_LANES = 128
_FP8_PALLAS_DOT_MAX_GENERATION = 6


@functools.cache
def _tpu_generation() -> int | None:
    """This chip's TPU generation, or None where there is no TPU to ask."""
    try:
        from jax.experimental.pallas import tpu as pltpu

        return int(pltpu.get_tpu_info().generation)
    except Exception:  # noqa: BLE001 - no TPU, or a jax without the record
        return None


def _fp8_dot_tiled_block_n(m: int, k: int, n: int) -> int | None:
    """Output columns per grid step of the tiled kernel, or None if none fits."""
    best = None
    for block_n in range(_FP8_PALLAS_DOT_LANES, n + 1, _FP8_PALLAS_DOT_LANES):
        if n % block_n:
            continue
        # Both bounds grow with block_n, so the first miss ends the search.
        if k * block_n > FP8_PALLAS_DOT_TILED_MAX_W_BLOCK_BYTES:
            break
        if 2 * (m * k + k * block_n + 4 * m * block_n) > (
            FP8_PALLAS_DOT_TILED_MAX_VMEM_BYTES
        ):
            break
        best = block_n
    return best


def fp8_dot_plan(x_q, w_q) -> tuple[str, int] | None:
    """How `fp8_dot` runs this contraction, or None for the XLA dot.

    `("single", n)` for the single-block kernel, `("tiled", block_n)` for the
    output-column grid. Reads only `.shape` and `.dtype`, so a
    `jax.ShapeDtypeStruct` standing in for an activation that has not been
    quantized yet is enough.
    """
    if os.environ.get(FP8_PALLAS_DOT_ENV, "1") == "0":
        return None
    fp8 = jnp.dtype(jnp.float8_e4m3fn)
    if jnp.dtype(x_q.dtype) != fp8 or jnp.dtype(w_q.dtype) != fp8:
        return None
    if len(x_q.shape) != 2 or len(w_q.shape) != 2:
        return None
    m, k = x_q.shape
    n = w_q.shape[1]
    if (
        m == 0
        or m % _FP8_PALLAS_DOT_ROW_MULTIPLE
        or k % _FP8_PALLAS_DOT_LANES
        or n % _FP8_PALLAS_DOT_LANES
    ):
        return None
    generation = _tpu_generation()
    if generation is None or generation > _FP8_PALLAS_DOT_MAX_GENERATION:
        return None
    if k * n + m * k + 4 * m * n <= FP8_PALLAS_DOT_MAX_OPERAND_BYTES:
        return ("single", n)
    block_n = _fp8_dot_tiled_block_n(m, k, n)
    return None if block_n is None else ("tiled", block_n)


def fp8_dot_uses_pallas(x_q, w_q) -> bool:
    """Whether `fp8_dot` runs this contraction in a Pallas kernel."""
    return fp8_dot_plan(x_q, w_q) is not None


def _fp8_dot_kernel(x_ref, w_ref, o_ref):
    o_ref[...] = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)


def fp8_dot(x_q: jax.Array, w_q: jax.Array) -> jax.Array:
    """`(m, k) @ (k, n)` on float8_e4m3fn operands, accumulated in f32.

    The XLA dot_general everywhere except where `fp8_dot_plan` says
    otherwise; see the note above for why and what was measured.
    """
    plan = fp8_dot_plan(x_q, w_q)
    if plan is None:
        return jax.lax.dot_general(
            x_q,
            w_q,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    m, k = x_q.shape
    n = w_q.shape[1]
    out_shape = jax.ShapeDtypeStruct((m, n), jnp.float32)
    kind, block_n = plan
    if kind == "single":
        return pl.pallas_call(
            _fp8_dot_kernel,
            out_shape=out_shape,
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=FP8_PALLAS_DOT_VMEM_LIMIT_BYTES
            ),
            name="fp8_linear_dot",
        )(x_q, w_q)
    return pl.pallas_call(
        _fp8_dot_kernel,
        out_shape=out_shape,
        grid=(n // block_n,),
        in_specs=[
            pl.BlockSpec((m, k), lambda j: (0, 0)),
            pl.BlockSpec((k, block_n), lambda j: (0, j)),
        ],
        out_specs=pl.BlockSpec((m, block_n), lambda j: (0, j)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=FP8_PALLAS_DOT_VMEM_LIMIT_BYTES,
        ),
        name="fp8_linear_dot_tiled",
    )(x_q, w_q)


def fp8_dot_quantized_matmul(
    x: jax.Array, w_q: jax.Array, w_scale: jax.Array
) -> jax.Array:
    """`xla_quantized_matmul` with quantized activations, on `fp8_dot`.

    The same steps in the same order -- quantize the rows, contract, apply the
    row scale, apply the channel scale, cast back -- with the contraction
    alone handed to `fp8_dot`. Kept beside `xla_quantized_matmul` rather than
    folded into it: that function is the reference other kernels are checked
    against and several callers run it where a Pallas call is not wanted.
    """
    x_q, x_scale = quantize_tensor(x, w_q.dtype)
    out = fp8_dot(x_q, w_q).astype(jnp.float32)
    out *= x_scale
    out *= jnp.expand_dims(w_scale, 0)
    return out.astype(x.dtype)


def next_multiple(x, multiple):
    return ((x + multiple - 1) // multiple) * multiple


def get_kernel_name(tuned_value: TunedValue):
    batch_block_size = tuned_value.batch_block_size
    out_block_size = tuned_value.out_block_size
    in_block_size = tuned_value.in_block_size
    return (
        f"quantized_matmul_kernel_{batch_block_size}_{out_block_size}_{in_block_size}"
    )


def xla_quantized_matmul(
    x: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
    quantize_activation=True,
) -> jax.Array:
    """
    Reference (pure JAX) implementation of the quantized matmul kernel.

    Weights are in the canonical (k, n) layout, so this is a plain
    `(m, k) @ (k, n)` contraction. Callers holding an N-major
    `[n_output_features, n_input_features]` weight (the Pallas kernels and
    their tests) transpose at the call site.

    Args:
        x:  Activation.
        x: Activation. [num_tokens, n_input_features]
        w_q: Weight quantized array. [n_input_features, n_output_features]
        w_scale: Weight quantization scale. [n_output_features]

    Returns:
        Output of the quantized matmul.
    """
    if quantize_activation:
        acc_dtype = jnp.float32
        if quantize_activation and jnp.issubdtype(w_q.dtype, jnp.integer):
            acc_dtype = jnp.int32

        x_q, x_scale = quantize_tensor(x, w_q.dtype)
        out = jax.lax.dot_general(
            x_q,
            w_q,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=acc_dtype,
        ).astype(jnp.float32)
        out *= x_scale
    else:
        out = jax.lax.dot_general(
            x,
            w_q,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    out *= jnp.expand_dims(w_scale, 0)
    return out.astype(x.dtype)


def xla_quantized_batched_matmul(
    x: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
    dimension_numbers: tuple,
    quantize_activation: bool = True,
) -> jax.Array:
    """Quantized matmul with batch dimensions via dot_general.

    Generalizes xla_quantized_matmul to support batch dimensions (axes
    shared between both operands that appear in the output). Uses
    jax.lax.dot_general with configurable dimension_numbers.

    Args:
        x: Activation tensor (e.g. [T, N, H]).
        w_q: Quantized weight (e.g. [A, N, H]).
        w_scale: Per-output-channel weight scale (e.g. [A]).
        dimension_numbers: ``((contracting_x, contracting_w),
            (batch_x, batch_w))`` for dot_general.
        quantize_activation: Whether to dynamically quantize activations.

    Returns:
        Output of the batched quantized matmul. Shape is determined by
        dot_general: batch dims first, then lhs free dims, then rhs free dims.
    """
    contract_dims, batch_dims = dimension_numbers

    if quantize_activation:
        acc_dtype = jnp.float32
        if jnp.issubdtype(w_q.dtype, jnp.integer):
            acc_dtype = jnp.int32

        x_q, x_scale = quantize_tensor(x, w_q.dtype)
        out = jax.lax.dot_general(
            x_q,
            w_q,
            dimension_numbers=(contract_dims, batch_dims),
            preferred_element_type=acc_dtype,
        ).astype(jnp.float32)
        # Permute x_scale to match dot_general output ordering.
        # dot_general output: batch dims, lhs free dims, rhs free dims.
        # x_scale has same shape as x but with contracting dim(s) as 1.
        contract_set = set(contract_dims[0])
        batch_set = set(batch_dims[0])
        lhs_free = [
            i for i in range(x.ndim) if i not in contract_set and i not in batch_set
        ]
        perm = list(batch_dims[0]) + lhs_free + list(contract_dims[0])
        if perm != list(range(x.ndim)):
            x_scale = jnp.transpose(x_scale, perm)
        out *= x_scale
    else:
        out = jax.lax.dot_general(
            x,
            w_q,
            dimension_numbers=(contract_dims, batch_dims),
            preferred_element_type=jnp.float32,
        )

    # Broadcast w_scale to match the output shape.
    # dot_general output order: batch dims, lhs free dims, rhs free dims.
    # w_scale is per-output-channel (rhs free dims), so expand leading dims.
    n_leading = out.ndim - w_scale.ndim
    for _ in range(n_leading):
        w_scale = jnp.expand_dims(w_scale, 0)
    out *= w_scale
    return out.astype(x.dtype)


def quantize_array(
    x: jax.Array,  # [bs_block_size, in_block_size]
    x_abs_max: jax.Array,  # [1, bs_block_size]
    quant_dtype: jnp.dtype,
):
    is_float = jnp.issubdtype(quant_dtype, jnp.floating)
    dtype_info = jnp.finfo(quant_dtype) if is_float else jnp.iinfo(quant_dtype)
    dtype_max = float(dtype_info.max)

    # TODO(kyuyeunk): Investigate performance gain from non xlu transpose.
    scale = jnp.transpose(x_abs_max / dtype_max)
    scale_inv = jnp.nan_to_num(1 / scale, dtype_max)
    return (x * scale_inv).astype(quant_dtype), scale.astype(jnp.float32)


def get_vmem_limit(
    n_batch: int,
    n_out: int,
    n_in: int,
    batch_block_size: int,
    out_block_size: int,
    in_block_size: int,
    x_dtype: jnp.dtype,
    x_q_dtype: jnp.dtype,
    w_q_dtype: jnp.dtype,
    scale_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
    acc_dtype: jnp.dtype,
    save_acc: bool,
    save_x_q: bool,
    upper_limit_bytes: int,
):
    """Calculate VMEM limit for the kernel."""

    # Calculate in/out VMEM size.
    x_size = batch_block_size * in_block_size * dtypes.itemsize_bits(x_dtype)
    x_abs_max_size = batch_block_size * dtypes.itemsize_bits(scale_dtype)
    w_q_size = out_block_size * in_block_size * dtypes.itemsize_bits(w_q_dtype)
    w_scale_size = out_block_size * dtypes.itemsize_bits(scale_dtype)
    out_size = batch_block_size * out_block_size * dtypes.itemsize_bits(out_dtype)

    vmem_in_out = x_size + x_abs_max_size + w_q_size + w_scale_size + out_size
    vmem_in_out *= 2  # Account for compute and vreg spills.

    # Account for double buffering.
    # Double buffering is used only if there are multiple blocks per in/out.
    vmem_in_out += x_size if (n_batch > 1 or n_in > 1) else 0
    vmem_in_out += x_abs_max_size if (n_batch > 1) else 0
    vmem_in_out += w_q_size if (n_out > 1 or n_in > 1) else 0
    vmem_in_out += w_scale_size if (n_out > 1) else 0
    vmem_in_out += out_size if (n_batch > 1 or n_out > 1) else 0

    # Calculate scratch VMEM size.
    acc_size = batch_block_size * out_block_size * dtypes.itemsize_bits(acc_dtype)
    x_q_size = batch_block_size * in_block_size * dtypes.itemsize_bits(x_q_dtype)
    x_scale_size = batch_block_size * dtypes.itemsize_bits(scale_dtype)

    vmem_scratch = acc_size if save_acc else 0
    vmem_scratch += x_q_size + x_scale_size if save_x_q else 0
    vmem_scratch *= 2  # Account for compute and vreg spills.

    # Add in/out and scratch VMEM size.
    vmem_used = vmem_in_out + vmem_scratch
    vmem_used_bytes = vmem_used // 8  # Convert bits to bytes.
    # Specify upper limit. Defaults to 96MB.
    vmem_limit_bytes = min(vmem_used_bytes, upper_limit_bytes)

    return vmem_limit_bytes


def validate_inputs(
    x: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
    x_abs_max: jax.Array | None,
    batch_block_size: int,
    out_block_size: int,
    in_block_size: int,
):
    """Verify inputs invoking the kernel."""

    # Verify input shapes.
    if x.shape[1] != w_q.shape[1]:
        raise ValueError(f"{x.shape[1]=} must be equal to {w_q.shape[1]=}")
    if w_q.shape[0] != w_scale.shape[1] and (
        w_scale.ndim == 3 and w_q.shape[0] != w_scale.shape[2]
    ):
        raise ValueError(f"{w_q.shape[0]=} must be equal to {w_scale.shape[1]=}")
    if x_abs_max is not None and x_abs_max.shape != (1, x.shape[0]):
        raise ValueError(f"{x_abs_max.shape=} must be equal to (1, {x.shape[0]=})")
    if x.shape[0] % batch_block_size != 0:
        raise ValueError(f"{x.shape[0]=} must be a multiple of {batch_block_size=}")
    if w_q.shape[0] % out_block_size != 0:
        raise ValueError(f"{w_q.shape[0]=} must be a multiple of {out_block_size=}")
    if x.shape[1] % in_block_size != 0:
        raise ValueError(f"{x.shape[1]=} must be a multiple of {in_block_size=}")


def get_max_min(target_dtype):
    if jnp.issubdtype(target_dtype, jnp.floating):
        return jnp.finfo(target_dtype).max.astype(jnp.float32), jnp.finfo(
            target_dtype
        ).min.astype(jnp.float32)
    else:
        return jnp.iinfo(target_dtype).max, jnp.iinfo(target_dtype).min


def quantize_block(data, axis, target_dtype):
    """Calculates scale and quantizes a block of data."""
    abs_max = jnp.max(
        jnp.abs(data),
        axis=axis,
        keepdims=True,
    )
    dtype_max, dtype_min = get_max_min(target_dtype)
    scale = abs_max / dtype_max
    scale = jnp.where(scale == 0, 1.0, scale)

    if jnp.issubdtype(target_dtype, jnp.floating):
        data_q = (data / scale).clip(dtype_min, dtype_max).astype(target_dtype)
    else:
        data_q = jnp.round(data / scale).astype(target_dtype)
    return data_q, scale
