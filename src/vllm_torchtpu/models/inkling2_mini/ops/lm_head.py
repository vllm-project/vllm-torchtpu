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
"""Inkling2's unembedding: bf16 operands, fp32 logits.

The checkpoint's unembedding runs in bf16 with an fp32 output
(``fwd_output_dtype``); rounding the logits to bf16 costs ~0.2 absolute error
before the softcap. One bf16 pass whose exact products sum in fp32 matches an
fp32 matmul of the bf16 values, without an fp32 copy of the weight.
"""

from __future__ import annotations

from typing import cast

import jax
import jax.numpy as jnp
import torch
from torch import nn
from torch.tpu import pallas
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)


def fp32_accumulate_matmul_nt(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x [..., K] @ weight[N, K].T`` with the fp32 accumulator as the result."""
    if x.device.type != "tpu":
        return torch.matmul(x.float(), weight.float().t())
    return _matmul_nt_op(x, weight)


@pallas.jax_op("pallas::inkling2_mini_fp32_accumulate_matmul_nt")
def _matmul_nt_op(x: jax.Array, weight: jax.Array) -> jax.Array:
    return jax.lax.dot_general(
        x,
        weight,
        (((x.ndim - 1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )


@_matmul_nt_op.register_fake
def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty(*x.shape[:-1], weight.shape[0], dtype=torch.float32)


class Inkling2LMHeadMethod(UnquantizedEmbeddingMethod):
    """The bf16 unembedding with fp32 logits, before the softcap."""

    def apply(
        self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        assert bias is None, "Inkling2's unembedding has no bias"
        return fp32_accumulate_matmul_nt(x, cast(torch.Tensor, layer.weight))
