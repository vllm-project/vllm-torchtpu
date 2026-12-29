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
"""Torch ops for kernels/fused_add_rmsnorm.py: residual add + RMSNorm
(TPU_FUSED_ADD_RMSNORM_MAX_ROWS) and its FP8-quantizing form
(TPU_ADD_RMSNORM_FP8_MAX_ROWS).

An op takes every step; inside it, the jax function picks the Pallas call or
the XLA math from the step's static row count, so the traced torch graph is
the same for every token bucket.
"""

from typing import Any

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas

from vllm_torchtpu.kernels.fused_add_rmsnorm import (
    fused_add_rms_norm,
    fused_add_rms_norm_fp8,
)

# One op per key (eps, max_rows[, write_y]), built by the builders below outside
# torch.compile tracing.
_ops: dict[tuple[float, int], Any] = {}
_fp8_ops: dict[tuple[float, int, bool], Any] = {}


def build_fused_add_rmsnorm_op(eps: float, max_rows: int) -> Any:
    """Builds (once per key) the op `(x [T, H], residual [T, H], w [H] f32) ->
    (normed [T, H], new residual [T, H])`. Call at module init."""
    key = (float(eps), int(max_rows))
    if key in _ops:
        return _ops[key]

    def _fused_add_rmsnorm(
        x: jax.Array, residual: jax.Array, weight: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return fused_add_rms_norm(x, residual, weight, key[0], max_rows=key[1])

    op = pallas.jax_op(f"pallas::fused_add_rmsnorm_{len(_ops)}", _fused_add_rmsnorm)

    def _fake(
        x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del residual, weight
        return torch.empty_like(x), torch.empty_like(x)

    op.register_fake(_fake)
    _ops[key] = op
    return op


def build_fused_add_rmsnorm_fp8_op(
    eps: float, max_rows: int, write_y: bool = True
) -> Any:
    """Builds (once per key) the op `(x [T, H], residual [T, H], w [H] f32) ->
    (normed [T, H], new residual [T, H], FP8 bits uint8 [T, H], scales f32
    [T, 1])`: the rows and scales `fp8_linear_op.prequantized_fp8_matmul`
    takes; without `normed` when not `write_y`. Call at module init."""
    key = (float(eps), int(max_rows), bool(write_y))
    if key in _fp8_ops:
        return _fp8_ops[key]

    def _fused_add_rmsnorm_fp8(
        x: jax.Array, residual: jax.Array, weight: jax.Array
    ) -> tuple[jax.Array, ...]:
        *ys, q, scale = fused_add_rms_norm_fp8(
            x,
            residual,
            weight,
            key[0],
            jnp.float8_e4m3fn,
            max_rows=key[1],
            write_y=key[2],
        )
        return *ys, jax.lax.bitcast_convert_type(q, jnp.uint8), scale

    op = pallas.jax_op(
        f"pallas::fused_add_rmsnorm_fp8_{len(_fp8_ops)}", _fused_add_rmsnorm_fp8
    )

    def _fake(
        x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        del residual, weight
        # Distinct tensors: the trace maps each output to its object.
        ys = tuple(torch.empty_like(x) for _ in range(2 if write_y else 1))
        return (
            *ys,
            x.new_empty(x.shape, dtype=torch.uint8),
            x.new_empty((x.shape[0], 1), dtype=torch.float32),
        )

    op.register_fake(_fake)
    _fp8_ops[key] = op
    return op
