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
"""Torch custom op for ``attn_output * sigmoid(gate)`` using native XLA logistic."""

import jax
import torch
from torch_tpu._internal import pallas


def _sigmoid_gate_mul_fn(
    attn_output: jax.Array, gate: jax.Array
) -> jax.Array:
    return attn_output * jax.nn.sigmoid(gate)


_sigmoid_gate_mul_op = pallas.jax_op(
    "pallas::sigmoid_gate_mul", _sigmoid_gate_mul_fn
)
_sigmoid_gate_mul_op.register_fake(
    lambda attn_output, gate: torch.empty_like(attn_output)
)


def fused_sigmoid_gate_mul_tpu(
    attn_output: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    """Compute ``attn_output * sigmoid(gate)`` via ``stablehlo.logistic``."""
    return _sigmoid_gate_mul_op(attn_output, gate)
