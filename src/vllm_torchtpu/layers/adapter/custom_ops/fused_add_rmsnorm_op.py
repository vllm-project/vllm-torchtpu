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
"""Torch op for kernels/fused_add_rmsnorm.py (TPU_FUSED_ADD_RMSNORM_MAX_ROWS).

The op takes every step; inside it, the jax function picks the Pallas call or
the XLA math from the step's static row count, so the traced torch graph is
the same for every token bucket.
"""

from typing import Any

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.kernels.fused_add_rmsnorm import fused_add_rms_norm

# One op per (eps, max_rows), built by `build_fused_add_rmsnorm_op` outside
# torch.compile tracing.
_ops: dict[tuple[float, int], Any] = {}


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
