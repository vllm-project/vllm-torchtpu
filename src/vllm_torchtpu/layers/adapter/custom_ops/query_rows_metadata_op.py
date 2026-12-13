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
"""Torch ops around `query_rows.query_rows_metadata`: one op per row block,
since the block index is static."""

from typing import Any

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import query_rows

# Built by `register_query_rows_metadata_ops` outside tracing: Dynamo traces
# into a cached builder instead of returning its cached op.
_ops: dict[int, Any] = {}


def register_query_rows_metadata_ops(num_blocks: int) -> None:
    """Build ``pallas::rpa_query_rows_<i>`` for row blocks i < `num_blocks`;
    call it at layer init, before a compiled forward uses
    `query_rows_metadata`."""
    for i in range(num_blocks):
        if i in _ops:
            continue

        def _cut(
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            block_positions: jax.Array,
            i: int = i,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            rows = block_positions.shape[0]
            return query_rows.query_rows_metadata(
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                lo=i * rows,
                rows=rows,
            )

        op = pallas.jax_op(f"pallas::rpa_query_rows_{i}", _cut)
        op.register_fake(
            lambda seq_lens, block_tables, query_start_loc, distribution, _: (
                torch.empty_like(seq_lens),
                torch.empty_like(block_tables),
                torch.empty_like(query_start_loc),
                torch.empty_like(distribution),
            )
        )
        _ops[i] = op


def query_rows_metadata(
    seq_lens: torch.Tensor,
    block_tables: torch.Tensor,
    query_start_loc: torch.Tensor,
    request_distribution: torch.Tensor,
    block_positions: torch.Tensor,
    block: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The attention metadata cut to row block `block` of equal blocks of as
    many rows as `block_positions` (the step's positions of those rows; only
    its length is read, and it is the same tensor in every layer, so XLA can
    share the cut between layers)."""
    return _ops[block](
        seq_lens, block_tables, query_start_loc, request_distribution, block_positions
    )
