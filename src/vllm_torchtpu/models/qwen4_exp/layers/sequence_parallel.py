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
"""Moves the Qwen4Exp hidden stream between its complete and per-rank form.

Under sequence parallel a TP rank holds one contiguous share of the tokens.
These follow upstream vLLM's helpers
(vllm/models/common/ops/sequence_parallel.py) with two differences that the
compiled TPU program needs. Row counts stay expressions of the token count,
because the model is traced once for every number of tokens. The rank reaches
the program as a tensor, because the ranks share one compiled program.
"""

from __future__ import annotations

import torch
from torch import nn
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_reduce_scatter,
)
from vllm.utils.math_utils import cdiv


def _pad_to_shares(x: torch.Tensor) -> torch.Tensor:
    """Appends zero rows until every TP rank's share has the same row count."""
    tp_size = get_tensor_model_parallel_world_size()
    padded_tokens = cdiv(x.shape[0], tp_size) * tp_size
    return nn.functional.pad(x, (0, 0, 0, padded_tokens - x.shape[0]))


class SequenceParallelShard(nn.Module):
    """Takes this rank's share of rows that every rank holds."""

    def __init__(self) -> None:
        super().__init__()
        self.tp_rank: torch.Tensor
        self.register_buffer(
            "tp_rank",
            torch.tensor(get_tensor_model_parallel_rank(), dtype=torch.int32),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns this rank's share.

        Args:
          x: [tokens, width], the same on every rank.

        Returns:
          [ceil(tokens / tp_size), width]. Rows past the last token are zero.
        """
        x = _pad_to_shares(x)
        local_tokens = x.shape[0] // get_tensor_model_parallel_world_size()
        rows = self.tp_rank * local_tokens + torch.arange(local_tokens, device=x.device)
        return x.index_select(0, rows)


def sp_all_gather(x: torch.Tensor, *, num_tokens: int) -> torch.Tensor:
    """Returns the rows of all ranks, in token order, on every rank.

    Args:
      x: [ceil(num_tokens / tp_size), width], this rank's share.
      num_tokens: Number of tokens before they were shared out.

    Returns:
      [num_tokens, width].
    """
    return tensor_model_parallel_all_gather(x, 0).narrow(0, 0, num_tokens)


def sp_reduce_scatter(x: torch.Tensor) -> torch.Tensor:
    """Sums the ranks' partial rows and returns this rank's share of the sum.

    Args:
      x: [tokens, width], this rank's part of a sum over the TP ranks.

    Returns:
      [ceil(tokens / tp_size), width]. Rows past the last token are zero.
    """
    return tensor_model_parallel_reduce_scatter(_pad_to_shares(x), 0)
