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
"""VMEM residual-stream epilogue fused into hierarchical reduce-scatter kernels."""

from typing import Any

import jax
import jax.numpy as jnp

from vllm_torchtpu.kernels.quantized_matmul.util import quantize_block
from vllm_torchtpu.kernels.rmsnorm_fp8 import _rmsnorm


def apply_residual_epilogue(
    reduced: jax.Array,
    residual: jax.Array,
    *,
    post_norm_weight: jax.Array | None,
    scale: jax.Array | None,
    next_norm_weight: jax.Array | None,
    eps: float,
    next_act_dtype: Any = jnp.float8_e4m3fn,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Runs post-norm, residual add, optional scale, and next-norm output.

    Returns `(residual_out, x_next, x_scale)`, where `x_next` is quantized FP8
    (with `x_scale`) when `next_act_dtype == jnp.float8_e4m3fn`, `bf16` (with
    `x_scale=None`) when `next_act_dtype == jnp.bfloat16`, or `(None, None)`
    when `next_norm_weight` is `None`.
    """
    if post_norm_weight is not None:
        reduced = _rmsnorm(reduced, post_norm_weight, eps, gamma_offset=0.0).astype(
            jnp.bfloat16
        )
    residual_out = (reduced.astype(jnp.float32) + residual.astype(jnp.float32)).astype(
        jnp.bfloat16
    )
    if scale is not None:
        residual_out = residual_out * scale.astype(jnp.bfloat16)
    if next_norm_weight is None:
        return residual_out, None, None
    normed = _rmsnorm(residual_out, next_norm_weight, eps, gamma_offset=0.0)
    if jnp.dtype(next_act_dtype) == jnp.bfloat16:
        return residual_out, normed.astype(jnp.bfloat16), None
    if jnp.dtype(next_act_dtype) != jnp.float8_e4m3fn:
        raise ValueError(f"Unsupported next_act_dtype: {next_act_dtype}")
    x_q, x_scale = quantize_block(
        normed,
        axis=-1,
        target_dtype=jnp.float8_e4m3fn,
    )
    return residual_out, x_q, x_scale.astype(jnp.float32)
