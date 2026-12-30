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
"""Torch entry point of the decode weight-stream matmul, ``kernels/decode_matmul``."""

from typing import Any

import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu.kernels.decode_matmul import decode_matmul as decode_matmul_jax
from vllm_torchtpu.kernels.decode_matmul import supports_decode_matmul

# The op, built once outside torch.compile tracing (Dynamo traces through a
# functools.cache wrapper and cannot build a jax_op inside a graph).
_ops: dict[str, Any] = {}


def prebuild_decode_matmul_op() -> None:
    """Build and cache the op outside compile-time tracing."""
    if "decode_matmul" in _ops:
        return
    op = pallas.jax_op("pallas::decode_matmul", decode_matmul_jax)
    op.register_fake(
        lambda x, w: torch.empty(x.shape[0], w.shape[1], device=x.device, dtype=x.dtype)
    )
    _ops["decode_matmul"] = op


def supports_torch_decode_matmul(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``decode_matmul(x, weight)`` takes these 2-D torch tensors."""
    return (
        x.dtype == weight.dtype == torch.bfloat16
        and x.dim() == weight.dim() == 2
        and supports_decode_matmul(x.shape[0], *weight.shape, jnp.bfloat16)
    )


def decode_matmul(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x [M, K] @ weight [K, N]`` through the Pallas weight stream.

    ``weight`` must be K-major on the device; the caller checks
    ``supports_torch_decode_matmul`` and calls ``prebuild_decode_matmul_op``
    first.
    """
    return _ops["decode_matmul"](x, weight)


__all__ = [
    "decode_matmul",
    "prebuild_decode_matmul_op",
    "supports_torch_decode_matmul",
]
