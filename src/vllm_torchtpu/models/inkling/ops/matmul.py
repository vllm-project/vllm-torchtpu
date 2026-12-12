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
"""``x @ weight.T`` of bf16 operands with the fp32 accumulator as the result.

One bf16 pass whose exact products sum in fp32: what an fp32 matmul of the
bf16 values computes (the router's ``F.linear(x.float(), w.float())``),
without an fp32 copy of the weight, and logits that keep the fp32
accumulator instead of rounding it to bf16.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas


def fp32_accumulate_matmul_nt(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x [..., K] @ weight[N, K].T`` as fp32 ``[..., N]``."""
    if x.device.type != "tpu":
        return torch.matmul(x.float(), weight.float().t())
    return _matmul_nt_op(x, weight)


@pallas.jax_op("pallas::inkling_fp32_accumulate_matmul_nt")
def _matmul_nt_op(x: jax.Array, weight: jax.Array) -> jax.Array:
    return jax.lax.dot_general(
        x,
        weight,
        (((x.ndim - 1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )


@_matmul_nt_op.register_fake
def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]), dtype=torch.float32)
