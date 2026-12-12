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
"""Torch ops around `rope_inputs.rope_qkv_rows`: one op per row block, since
the block index is static."""

from typing import Any

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import rope_inputs

# Built by `register_rope_qkv_ops` outside tracing: Dynamo traces into a cached
# builder instead of returning its cached op.
_rope_qkv_ops: dict[tuple[int, int], Any] = {}


def _new_buffers(
    qkv: torch.Tensor, num_blocks: int
) -> tuple[torch.Tensor, torch.Tensor]:
    head = rope_inputs.HEAD_DIM
    num_tokens = num_blocks * qkv.shape[0]
    pairs = qkv.shape[1] // head // 2 - 1
    return (
        qkv.new_empty((1, num_tokens, pairs, 2, head)),
        qkv.new_empty((num_tokens, 1, 2, head)),
    )


def register_rope_qkv_ops(num_blocks: int) -> None:
    """Build ``pallas::rope_qkv_rows_<i>_of_<num_blocks>`` for the row blocks
    of a layer whose tokens are projected in `num_blocks` equal row blocks;
    call it at layer init, before a compiled forward uses ``rope_qkv_rows``."""
    for i in range(num_blocks):
        if (i, num_blocks) in _rope_qkv_ops:
            continue
        name = f"pallas::rope_qkv_rows_{i}_of_{num_blocks}"
        if i == 0:

            def _first(
                qkv: jax.Array, cos_sin: jax.Array, num_blocks: int = num_blocks
            ) -> tuple[jax.Array, jax.Array]:
                return rope_inputs.rope_qkv_rows(
                    qkv, cos_sin, block=0, num_tokens=num_blocks * qkv.shape[0]
                )

            op = pallas.jax_op(name, _first)
            op.register_fake(
                lambda qkv, cos_sin, num_blocks=num_blocks: _new_buffers(
                    qkv, num_blocks
                )
            )
        else:

            def _next(
                qkv: jax.Array,
                cos_sin: jax.Array,
                q: jax.Array,
                kv: jax.Array,
                i: int = i,
            ) -> tuple[jax.Array, jax.Array]:
                return rope_inputs.rope_qkv_rows(
                    qkv, cos_sin, q, kv, block=i, num_tokens=kv.shape[0]
                )

            op = pallas.jax_op(name, _next)
            op.register_fake(
                lambda qkv, cos_sin, q, kv: (torch.empty_like(q), torch.empty_like(kv))
            )
        _rope_qkv_ops[(i, num_blocks)] = op


def rope_qkv_rows(
    qkv: torch.Tensor,
    cos_sin: torch.Tensor,
    buffers: tuple[torch.Tensor, torch.Tensor] | None,
    block: int,
    num_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`rope_inputs.rope_qkv_rows` on row block `block` of `num_blocks`:
    `(q, kv)`, the buffers with that block's rows written; block 0 makes the
    buffers (`buffers` None)."""
    op = _rope_qkv_ops[(block, num_blocks)]
    if buffers is None:
        return op(qkv, cos_sin)
    return op(qkv, cos_sin, *buffers)
