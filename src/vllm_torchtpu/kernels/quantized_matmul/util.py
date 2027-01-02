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

from collections.abc import Callable
from typing import Any

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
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
    x: jax.Array,
    dtype: jax.typing.DTypeLike,
    dim: int = -1,
    block_size: int | None = None,
    *,
    scale_dtype: Any = None,
):
    if block_size is not None:
        # Flatten all leading dims into a single batch dim for block
        # quantization, then restore the original shape.
        orig_shape = x.shape
        k_dim = orig_shape[-1]
        x_flat = x.reshape(-1, k_dim)
        n_dim = x_flat.shape[0]
        x_reshaped = x_flat.reshape(n_dim, -1, block_size)
        x_q, scale = quantize_block(
            x_reshaped, axis=-1, target_dtype=dtype, scale_dtype=scale_dtype
        )

        x_q = x_q.reshape(orig_shape)

        return x_q, scale.transpose(1, 2, 0).astype(jnp.float32)
    data_q, scale = quantize_block(
        x, axis=dim, target_dtype=dtype, scale_dtype=scale_dtype
    )
    return data_q, scale.astype(jnp.float32)


def next_multiple(x, multiple):
    return ((x + multiple - 1) // multiple) * multiple


def get_kernel_name(tuned_value: TunedValue):
    batch_block_size = tuned_value.batch_block_size
    out_block_size = tuned_value.out_block_size
    in_block_size = tuned_value.in_block_size
    return (
        f"quantized_matmul_kernel_{batch_block_size}_{out_block_size}_{in_block_size}"
    )


def xla_prequantized_matmul(
    x_q: jax.Array,
    x_scale: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
    out_dtype: jax.typing.DTypeLike,
) -> jax.Array:
    """Contraction half of `xla_quantized_matmul` on pre-quantized `[m, k]` rows."""
    acc_dtype = jnp.int32 if jnp.issubdtype(w_q.dtype, jnp.integer) else jnp.float32
    out = jax.lax.dot_general(
        x_q,
        w_q,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=acc_dtype,
    ).astype(jnp.float32)
    out *= x_scale
    out *= jnp.expand_dims(w_scale, 0)
    return out.astype(out_dtype)


def xla_quantized_matmul(
    x: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
    quantize_activation=True,
    *,
    act_quant_scale_dtype: Any = None,
) -> jax.Array:
    """
    Reference (pure JAX) implementation of the quantized matmul kernel.

    Weights are in the canonical (k, n) layout, so this is a plain
    `(m, k) @ (k, n)` contraction. Callers holding an N-major
    `[n_output_features, n_input_features]` weight (the Pallas kernels and
    their tests) transpose at the call site.

    Args:
        x: Activation. [num_tokens, n_input_features]
        w_q: Weight quantized array. [n_input_features, n_output_features]
        w_scale: Weight quantization scale. [n_output_features]

    Returns:
        Output of the quantized matmul.
    """
    if quantize_activation:
        x_q, x_scale = quantize_tensor(x, w_q.dtype, scale_dtype=act_quant_scale_dtype)
        return xla_prequantized_matmul(x_q, x_scale, w_q, w_scale, out_dtype=x.dtype)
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
    quant_dtype: jax.typing.DTypeLike,
):
    is_float = jnp.issubdtype(quant_dtype, jnp.floating)
    dtype_info = jnp.finfo(quant_dtype) if is_float else jnp.iinfo(quant_dtype)
    dtype_max = float(dtype_info.max)

    # TODO: Investigate performance gain from non xlu transpose.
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
    x_dtype: jax.typing.DTypeLike,
    x_q_dtype: jax.typing.DTypeLike,
    w_q_dtype: jax.typing.DTypeLike,
    scale_dtype: jax.typing.DTypeLike,
    out_dtype: jax.typing.DTypeLike,
    acc_dtype: jax.typing.DTypeLike,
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


def quantize_block(
    data: jax.Array,
    axis: int,
    target_dtype: Any,
    *,
    scale_dtype: Any = None,
):
    """Calculates scale and quantizes a block of data."""
    if scale_dtype is None:
        use_bf16_scale = False
    elif scale_dtype in ("bfloat16", jnp.bfloat16, jnp.dtype(jnp.bfloat16)):
        use_bf16_scale = True
    elif scale_dtype in ("float32", jnp.float32, jnp.dtype(jnp.float32)):
        use_bf16_scale = False
    else:
        raise ValueError(
            f"Unsupported scale_dtype={scale_dtype!r}. "
            "Expected None, 'bfloat16', or 'float32'."
        )

    abs_max = jnp.max(
        jnp.abs(data),
        axis=axis,
        keepdims=True,
    )
    dtype_max, dtype_min = get_max_min(target_dtype)
    if (
        use_bf16_scale
        and data.dtype == jnp.bfloat16
        and jnp.issubdtype(target_dtype, jnp.floating)
    ):
        # bf16 shares float32's 8-bit exponent range; keep the [M, K] division
        # in bf16 and return the exact bf16 divisor widened to float32.
        scale = (abs_max / dtype_max).astype(jnp.bfloat16)
        scale = jnp.where(scale == 0, jnp.ones_like(scale), scale)
        data_q = (data / scale).clip(float(dtype_min), float(dtype_max))
        return data_q.astype(target_dtype), scale.astype(jnp.float32)

    scale = abs_max / dtype_max
    scale = jnp.where(scale == 0, 1.0, scale)

    if jnp.issubdtype(target_dtype, jnp.floating):
        data_q = (data / scale).clip(dtype_min, dtype_max).astype(target_dtype)
    else:
        data_q = jnp.round(data / scale).astype(target_dtype)
    return data_q, scale


FP8_SCALE_LANES = 128
# Cap scoped Pallas VMEM at 7/8 of chip capacity (56 MiB on 64 MiB TPU_7X).
_FP8_VMEM_LIMIT_NUMERATOR = 7
_FP8_VMEM_LIMIT_DENOMINATOR = 8


def fp8_vmem_limit_bytes(vmem_capacity_bytes: int) -> int:
    """Scoped VMEM byte budget passed to ``pltpu.CompilerParams``."""
    return (
        vmem_capacity_bytes * _FP8_VMEM_LIMIT_NUMERATOR
    ) // _FP8_VMEM_LIMIT_DENOMINATOR


def validate_fp8_dtype(dtype: jnp.dtype, caller: str) -> jnp.dtype:
    """Validate that ``dtype`` is a 1-byte floating FP8 dtype."""
    resolved = jnp.dtype(dtype)
    if not (jnp.issubdtype(resolved, jnp.floating) and resolved.itemsize == 1):
        raise ValueError(
            f"{caller} requires a 1-byte floating FP8 dtype, got {resolved}"
        )
    return resolved


def validate_fp8_matmul_weights(
    w_q: jax.Array, w_s: jax.Array, k: int, caller: str
) -> int:
    """Validate canonical ``(k, n)`` FP8 ``w_q`` and 1D ``w_s``; return ``n``."""
    if w_q.ndim != 2 or w_q.shape[0] != k or w_q.shape[1] <= 0:
        raise ValueError(f"Expected 2D w_q with shape ({k}, N>0), got {w_q.shape}")
    validate_fp8_dtype(w_q.dtype, caller)
    n = w_q.shape[1]
    if (
        w_s.ndim != 1
        or w_s.shape[0] not in (1, n)
        or not jnp.issubdtype(w_s.dtype, jnp.floating)
    ):
        raise ValueError(
            f"Expected 1D floating per-channel ({n},) or per-tensor (1,) w_s, "
            f"got w_s.shape={w_s.shape}, dtype={w_s.dtype} for w_q.shape={w_q.shape}"
        )
    return n


def quantize_row_tile(
    x_f32: jax.Array, target_dtype: jnp.dtype
) -> tuple[jax.Array, jax.Array]:
    """Quantize a ``[bm, k]`` float32 tile and lane-broadcast scales to 128 lanes."""
    q, scale = quantize_block(x_f32, axis=1, target_dtype=target_dtype)
    return q, jnp.broadcast_to(scale, (x_f32.shape[0], FP8_SCALE_LANES))


def run_row_quant_pallas(
    kernel: Callable[..., Any],
    inputs: tuple[jax.Array, ...],
    *,
    m: int,
    k: int,
    bm: int,
    quant_dtype: jnp.dtype,
    in_specs: list[pl.BlockSpec],
    vmem_capacity_bytes: int,
    name: str,
) -> tuple[jax.Array, jax.Array]:
    """Run a row-quantizing Pallas kernel and return ``(x_q [m, k], x_s [m, 1])``."""
    x_q, s_wide = pl.pallas_call(
        kernel,
        out_shape=[
            jax.ShapeDtypeStruct((m, k), quant_dtype),
            jax.ShapeDtypeStruct((m, FP8_SCALE_LANES), jnp.float32),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(m // bm,),
            in_specs=in_specs,
            out_specs=[
                pl.BlockSpec((bm, k), lambda i: (i, 0)),
                pl.BlockSpec((bm, FP8_SCALE_LANES), lambda i: (i, 0)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            disable_bounds_checks=True,
            vmem_limit_bytes=fp8_vmem_limit_bytes(vmem_capacity_bytes),
        ),
        name=name,
    )(*inputs)
    return x_q, s_wide[:, :1]
