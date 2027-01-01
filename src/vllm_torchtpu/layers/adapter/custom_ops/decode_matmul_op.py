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

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu.kernels.decode_matmul import decode_matmul as decode_matmul_jax
from vllm_torchtpu.kernels.decode_matmul import supports_decode_matmul

# The op, built once outside torch.compile tracing (Dynamo traces through a
# functools.cache wrapper and cannot build a jax_op inside a graph).
_ops: dict[str, Any] = {}


@jax.jit
def _decode_matmul_head_first(x: jax.Array, head: jax.Array, w: jax.Array) -> jax.Array:
    # (x, head, w): the order `cat((head, w))` reads them on the steps this op
    # does not take (see `split_decode_matmul_weight`).
    return decode_matmul_jax(x, w, head)


def prebuild_decode_matmul_op() -> None:
    """Build and cache the ops outside compile-time tracing."""
    if "decode_matmul" in _ops:
        return
    op = pallas.jax_op("pallas::decode_matmul", decode_matmul_jax)
    op.register_fake(
        lambda x, w: torch.empty(x.shape[0], w.shape[1], device=x.device, dtype=x.dtype)
    )
    _ops["decode_matmul"] = op
    head_op = pallas.jax_op("pallas::decode_matmul_head", _decode_matmul_head_first)
    head_op.register_fake(
        lambda x, head, w: torch.empty(
            x.shape[0], w.shape[1], device=x.device, dtype=x.dtype
        )
    )
    _ops["decode_matmul_head"] = head_op


def supports_torch_decode_matmul(
    x: torch.Tensor, weight: torch.Tensor, head: torch.Tensor | None = None
) -> bool:
    """Whether ``decode_matmul(x, weight, head)`` takes these 2-D torch tensors."""
    head_rows = 0 if head is None else head.shape[0]
    return (
        x.dtype == weight.dtype == torch.bfloat16
        and x.dim() == weight.dim() == 2
        and head_rows + weight.shape[0] == x.shape[1]
        and weight.shape[0] % 128 == 0
        and supports_decode_matmul(
            x.shape[0], x.shape[1], weight.shape[1], jnp.bfloat16
        )
    )


def decode_matmul(
    x: torch.Tensor, weight: torch.Tensor, head: torch.Tensor | None = None
) -> torch.Tensor:
    """``x [M, K] @ cat(head, weight) [K, N]`` through the Pallas weight stream.

    ``weight`` (and ``head``) must be K-major on the device; the caller checks
    ``supports_torch_decode_matmul`` and calls ``prebuild_decode_matmul_op``
    first. ``head`` is taken as a VMEM operand, which XLA copies in ahead of
    the call (``split_decode_matmul_weight``).
    """
    if head is None:
        return _ops["decode_matmul"](x, weight)
    return _ops["decode_matmul_head"](x, head, weight)


def split_decode_matmul_weight(
    weight: torch.Tensor, head_bytes: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``weight [K, N]`` as new buffers ``(head, rest)`` for ``decode_matmul``:
    ``head`` its first rows, whole 128-row chunks of at most ``head_bytes``,
    leaving ``rest`` at least one chunk. None when no such split exists.

    A model that branches on the token count is traced once per branch, and
    the traces can share compiled buckets only if they take the same inputs
    in the same order (``compilation/shape_variants.py``): every branch has to
    read ``head`` before ``rest``, as ``decode_matmul`` and ``cat((head,
    rest))`` do.
    """
    rows = head_bytes // (weight.shape[1] * weight.element_size())
    rows = min(rows - rows % 128, weight.shape[0] - 128)
    if rows <= 0 or weight.shape[0] % 128:
        return None
    # Gathered, not sliced: torch_tpu kept a slice past row 0 as a view of the
    # weight's buffer even through `fresh_buffer`, and re-materialized it in a
    # program before every forward.
    index = torch.arange(weight.shape[0], device=weight.device)
    return weight.index_select(0, index[:rows]), weight.index_select(0, index[rows:])


__all__ = [
    "decode_matmul",
    "split_decode_matmul_weight",
    "prebuild_decode_matmul_op",
    "supports_torch_decode_matmul",
]
