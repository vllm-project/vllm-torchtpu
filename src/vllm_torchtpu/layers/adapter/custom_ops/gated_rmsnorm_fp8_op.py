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
"""Torch op for kernels/gated_rmsnorm_fp8.py: the GDN output's gated RMSNorm
and out_proj's FP8 activation quantization in one call.

Its rows are FP8 bits as uint8 and its scales `[m, 1]` float32, the form
`fp8_linear_op.prequantized_fp8_matmul` (out_proj's `apply_prequantized`)
takes.
"""

from typing import Any

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas

from vllm_torchtpu.kernels.gated_rmsnorm_fp8 import gated_rmsnorm_fp8
from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op

# One op per norm epsilon, built by `build_gated_rmsnorm_fp8_op` outside
# torch.compile tracing.
_ops: dict[float, Any] = {}


def build_gated_rmsnorm_fp8_op(eps: float) -> Any:
    """Builds (once per `eps`) the op `(o [T, H, D], z [T, H * D], w [D]) ->
    (uint8 [T, H * D], float32 [T, 1])`. Call at layer init."""
    fp8_linear_op.register_fp8_linear_ops()
    if eps in _ops:
        return _ops[eps]

    def _gated_rmsnorm_fp8(
        o: jax.Array, z: jax.Array, w: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        q, scale = gated_rmsnorm_fp8(o, z, w, eps)
        return jax.lax.bitcast_convert_type(q, jnp.uint8), scale

    op = pallas.jax_op(f"pallas::gated_rmsnorm_fp8_{len(_ops)}", _gated_rmsnorm_fp8)

    def _fake(
        o: torch.Tensor, z: torch.Tensor, w: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del w
        return (
            z.new_empty(z.shape, dtype=torch.uint8),
            o.new_empty((o.shape[0], 1), dtype=torch.float32),
        )

    op.register_fake(_fake)
    _ops[eps] = op
    return op
