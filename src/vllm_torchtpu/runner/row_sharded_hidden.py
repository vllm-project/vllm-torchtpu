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
"""Logit rows from final hidden states a model returns row-sharded over TP.

A sequence-parallel target ends its step with each TP rank holding a block of
the normed rows. Gathering every row for an LM head that reads a few of them
costs a full-size all-gather per step; instead the model returns its block
(`RowShardedFinalTarget`) and the LM head program gathers only the rows it
reads (`select_rows`).
"""

from typing import Protocol, runtime_checkable

import torch
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)


@runtime_checkable
class RowShardedFinalTarget(Protocol):
    def shard_final_hidden_states(self) -> None: ...

    def final_hidden_state_rows(self, num_tokens: int) -> int: ...


def row_shards_of(hidden_states: torch.Tensor, num_tokens: int) -> int:
    """How many TP ranks the ``num_tokens`` rows of a forward's final hidden
    states are split over: 1 when ``hidden_states`` holds them all, else the
    TP world size (rank r holds block r)."""
    rows = hidden_states.shape[0]
    if rows == num_tokens:
        return 1
    tp = get_tensor_model_parallel_world_size()
    if rows * tp != num_tokens:
        raise ValueError(
            f"final hidden states of {rows} rows are neither all {num_tokens} "
            f"rows nor one TP block of them (tp={tp})"
        )
    return tp


def all_rows(hidden_states: torch.Tensor, row_shards: int) -> torch.Tensor:
    """Every row of the full row space, for a reader that needs them all."""
    if row_shards == 1:
        return hidden_states
    return tensor_model_parallel_all_gather(hidden_states, 0)


def select_rows(
    hidden_states: torch.Tensor, rows: torch.Tensor, row_shards: int
) -> torch.Tensor:
    """``hidden_states[rows]`` of the full row space, where ``hidden_states``
    is this rank's block of ``row_shards`` equal row blocks (`row_shards_of`).
    Every rank picks the rows' offsets in its own block; one all-gather of
    those picks brings each row from its owner, so the result is the same
    rows, bit for bit."""
    if row_shards == 1:
        return torch.index_select(hidden_states, 0, rows)
    block = hidden_states.shape[0]
    # A gather clamps out-of-range indices to the full row space; clamp them
    # to it here, not to this rank's block.
    rows = rows.clamp(0, block * row_shards - 1)
    picks = tensor_model_parallel_all_gather(
        torch.index_select(hidden_states, 0, rows % block), 0
    )
    num_rows = rows.shape[0]
    owner_major = (rows // block) * num_rows + torch.arange(
        num_rows, dtype=rows.dtype, device=rows.device
    )
    return torch.index_select(picks, 0, owner_major)
