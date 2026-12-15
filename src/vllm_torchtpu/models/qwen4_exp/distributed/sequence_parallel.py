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
"""Collective and token-sharding helpers for sequence parallelism."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_reduce_scatter,
)
from vllm.utils.math_utils import cdiv


def tp_rank_buffer() -> torch.Tensor:
    """Returns this TP rank as a 1-element int32 tensor for buffer registration."""
    return torch.tensor([get_tensor_model_parallel_rank()], dtype=torch.int32)


def _pad_to_shares(x: torch.Tensor) -> torch.Tensor:
    """Pads dim 0 with zero rows so every TP rank receives an equal share."""
    tp_size = get_tensor_model_parallel_world_size()
    padded_tokens = cdiv(x.shape[0], tp_size) * tp_size
    # Pad by a static count then narrow so F.pad receives a pure int list under
    # dynamic shape tracing.
    pad = (0, 0) * (x.ndim - 1) + (0, tp_size - 1)
    return F.pad(x, pad).narrow(0, 0, padded_tokens)


def sp_shard(x: torch.Tensor, *, tp_rank: torch.Tensor) -> torch.Tensor:
    """Returns this TP rank's token slice from a replicated tensor.

    Args:
      x: [tokens, ...], replicated across TP ranks.
      tp_rank: 1-element int32 rank buffer.

    Returns:
      [ceil(tokens / tp_size), ...].
    """
    x = _pad_to_shares(x)
    tp_size = get_tensor_model_parallel_world_size()
    sharded = x.reshape(tp_size, x.shape[0] // tp_size, *x.shape[1:])
    return sharded.index_select(0, tp_rank).squeeze(0)


def sp_all_gather(x: torch.Tensor, *, num_tokens: int) -> torch.Tensor:
    """All-gathers token shards across TP ranks and slice by actual num_tokens.

    Args:
      x: [ceil(num_tokens / tp_size), ...], this rank's token shard.
      num_tokens: Number of real tokens.

    Returns:
      [num_tokens, ...].
    """
    return tensor_model_parallel_all_gather(x, 0).narrow(0, 0, num_tokens)


def sp_reduce_scatter(x: torch.Tensor) -> torch.Tensor:
    """Sums partial rows across TP ranks and returns this rank's token shard.

    Args:
      x: [tokens, ...], this rank's partial sum over the TP group.

    Returns:
      [ceil(tokens / tp_size), ...]. Trailing rows past ``tokens`` are zero.
    """
    return tensor_model_parallel_reduce_scatter(_pad_to_shares(x), 0)
