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
"""The op of the DFly token memory's SparseCore search (`dfly_memory.lookup`)."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas

from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info
from vllm_torchtpu.models.hy_v4_flash.kernels import token_memory_sc


@functools.cache
def sc_lookup_op(min_n: int, max_n: int, length: int, tail: int = 0):
    """`lookup` on the SparseCores as one op: `[rows, length + 2]` int32,
    the tokens, then the match and the valid count; with `tail`, the op
    takes the `[rows, tail]` tail after the anchors and each row's `[rows]`
    tail length."""
    info = get_sparse_core_info()
    assert info is not None, "no SparseCore on this chip"

    def search(history, slots, anchor, tail_tokens, tail_len=None):
        tokens, match, valid = token_memory_sc.token_memory_lookup(
            history,
            slots,
            anchor,
            min_n=min_n,
            max_n=max_n,
            length=length,
            sc_info=info,
            tail=tail_tokens,
            tail_len=tail_len,
        )
        return jnp.concatenate([tokens, match[:, None], valid[:, None]], axis=1)

    def run(history: jax.Array, slots: jax.Array, anchor: jax.Array) -> jax.Array:
        return search(history, slots, anchor, None)

    def run_tail(
        history: jax.Array,
        slots: jax.Array,
        anchor: jax.Array,
        tail: jax.Array,
        tail_len: jax.Array,
    ) -> jax.Array:
        return search(history, slots, anchor, tail, tail_len)

    def fake(history: torch.Tensor, slots: torch.Tensor, *_: torch.Tensor):
        return history.new_empty((slots.shape[0], length + 2), dtype=torch.int32)

    name = f"pallas::hy4_token_memory_sc_{min_n}_{max_n}_{length}_{tail}"
    op = pallas.jax_op(name, run_tail if tail else run)
    op.register_fake(fake)
    return op
